# Stage 1: Build assembly inference engine
FROM alpine:3.20 AS asm-builder
RUN apk add --no-cache nasm binutils make
WORKDIR /src
COPY . .
RUN make inference FAST_Q8=1

# Stage 2: Build Go HTTP wrapper (Ollama + Legacy API)
FROM golang:1.23-alpine AS go-builder
WORKDIR /app
COPY server.go .
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o /server server.go

# Stage 3: Final scratch image (Đặt layer lớn lên trước để tận dụng Docker layer cache)
FROM scratch
COPY model.asmbin /model.asmbin
COPY --from=asm-builder /src/build/asm-llm /asm-llm
COPY --from=go-builder /server /server

ENV THREADS=4
EXPOSE 8080
ENTRYPOINT ["/server"]
