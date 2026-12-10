package reqlog

import (
	"context"
	"crypto/tls"
	"fmt"
	"net/http"
	"os"
	"time"

	awsconfig "github.com/aws/aws-sdk-go-v2/config"
	"github.com/elastic/go-elasticsearch/v9"
	"github.com/opensearch-project/opensearch-go/v4"
	requestsigner "github.com/opensearch-project/opensearch-go/v4/signer/awsv2"
	"github.com/robcowart/aiproxy/pkg/config"
)

// retryStatus are the statuses the client transport retries. 429 is included because bulk rejections under load
// are normal.
var retryStatus = []int{http.StatusTooManyRequests, http.StatusBadGateway, http.StatusServiceUnavailable, http.StatusGatewayTimeout}

const maxTransportRetries = 3

func retryBackoff(attempt int) time.Duration {
	return min(time.Duration(attempt)*500*time.Millisecond, 5*time.Second)
}

// newStore builds a store with the official client for cfg.Output. With reader set, the reader credentials are used
// where they are given.
func newStore(ctx context.Context, cfg config.RequestLogConfig, reader bool) (*httpStore, error) {
	user, pass, apiKey := cfg.Username, cfg.Password, cfg.APIKey
	if reader && (cfg.Reader.Username != "" || cfg.Reader.APIKey != "") {
		user, pass, apiKey = cfg.Reader.Username, cfg.Reader.Password, cfg.Reader.APIKey
	}
	var caCert []byte
	if cfg.TLS.CAFile != "" {
		b, err := os.ReadFile(cfg.TLS.CAFile)
		if err != nil {
			return nil, fmt.Errorf("request_log.tls.ca_file: %w", err)
		}
		caCert = b
	}
	var transport http.RoundTripper
	if cfg.TLS.InsecureSkipVerify {
		t := http.DefaultTransport.(*http.Transport).Clone()
		t.TLSClientConfig = &tls.Config{InsecureSkipVerify: true}
		transport = t
	}

	switch Engine(cfg.Output) {
	case EngineElasticsearch:
		c, err := elasticsearch.NewClient(elasticsearch.Config{
			Addresses:           cfg.Addresses,
			Username:            user,
			Password:            pass,
			APIKey:              apiKey,
			CloudID:             cfg.CloudID,
			CACert:              caCert,
			Transport:           transport,
			RetryOnStatus:       retryStatus,
			MaxRetries:          maxTransportRetries,
			RetryBackoff:        retryBackoff,
			CompressRequestBody: true,
		})
		if err != nil {
			return nil, fmt.Errorf("elasticsearch client: %w", err)
		}
		return &httpStore{engine: EngineElasticsearch, perform: c.Perform}, nil

	case EngineOpenSearch:
		oc := opensearch.Config{
			Addresses:     cfg.Addresses,
			Username:      user,
			Password:      pass,
			CACert:        caCert,
			Transport:     transport,
			RetryOnStatus: retryStatus,
			MaxRetries:    maxTransportRetries,
			RetryBackoff:  retryBackoff,
			// The SigV4 signature covers the body as sent, so compression is only used without signing.
			CompressRequestBody: !cfg.AWS.Enabled,
		}
		if cfg.AWS.Enabled {
			awsCfg, err := awsconfig.LoadDefaultConfig(ctx, awsconfig.WithRegion(cfg.AWS.Region))
			if err != nil {
				return nil, fmt.Errorf("aws config: %w", err)
			}
			signer, err := requestsigner.NewSignerWithService(awsCfg, cfg.AWS.Service)
			if err != nil {
				return nil, fmt.Errorf("aws signer: %w", err)
			}
			oc.Signer = signer
		}
		c, err := opensearch.NewClient(oc)
		if err != nil {
			return nil, fmt.Errorf("opensearch client: %w", err)
		}
		return &httpStore{engine: EngineOpenSearch, perform: c.Perform}, nil
	}
	return nil, fmt.Errorf("unknown request log output %q", cfg.Output)
}
