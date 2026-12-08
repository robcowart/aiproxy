# syntax=docker/dockerfile:1.7

# Build aiproxy binary. Install Go 1.27.4 on Alpine 3.25.0 rather than using
# the published golang image, which is built on an older Alpine.
FROM alpine:3.25.0 AS builder

RUN apk add --no-cache ca-certificates

ARG TARGETARCH
RUN set -eu; \
    arch="${TARGETARCH:-}"; \
    if [ -z "$arch" ]; then \
      case "$(apk --print-arch)" in \
        x86_64) arch=amd64 ;; \
        aarch64) arch=arm64 ;; \
        *) echo "unsupported architecture: $(apk --print-arch)" >&2; exit 1 ;; \
      esac; \
    fi; \
    case "$arch" in \
      amd64) sha=7226736c2339719cda28fbf3a54d71aa63bcefe376e98cef00034268dab24840 ;; \
      arm64) sha=3392582988a273a87ab5043ee1b2c9c17a2c3c00580bf9326c47a2e0aaaeac92 ;; \
      *) echo "unsupported architecture: $arch" >&2; exit 1 ;; \
    esac; \
    wget -O /tmp/go.tgz "https://go.dev/dl/go1.27.4.linux-${arch}.tar.gz"; \
    echo "${sha}  /tmp/go.tgz" | sha256sum -c -; \
    tar -C /usr/local -xzf /tmp/go.tgz; \
    rm /tmp/go.tgz

ENV PATH=/usr/local/go/bin:$PATH \
    GOTOOLCHAIN=local

WORKDIR /src

COPY go.mod go.sum ./
RUN go mod download

COPY . .

RUN CGO_ENABLED=0 GOOS=linux \
    go build -trimpath -ldflags '-s -w' -o /out/aiproxy ./cmd/aiproxy

# Build aiproxy container
FROM alpine:3.25.0

RUN apk add --no-cache ca-certificates tzdata \
 && addgroup -g 9999 -S aiproxy \
 && adduser -u 9999 -S -G aiproxy -H -D aiproxy \
 && mkdir -p /etc/aiproxy \
 && chown -R aiproxy:aiproxy /etc/aiproxy

COPY --from=builder /out/aiproxy /usr/local/bin/aiproxy

USER aiproxy
WORKDIR /etc/aiproxy

EXPOSE 8080

ENTRYPOINT ["/usr/local/bin/aiproxy"]
CMD ["--config", "/etc/aiproxy/config.yaml"]
