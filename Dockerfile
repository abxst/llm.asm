# Stage 1: Build asm-llm từ source trong chính repo fork
FROM alpine:3.20 AS asm-builder
RUN apk add --no-cache nasm binutils make
WORKDIR /src
COPY . .
RUN make inference FAST_Q8=1

# Stage 2: Build static Go HTTP wrapper
FROM golang:1.23-alpine AS go-builder
WORKDIR /app
COPY server.go .
RUN CGO_ENABLED=0 GOOS=linux GOARCH=amd64 go build -ldflags="-s -w" -o /server server.go

# Stage 3: Final scratch image
FROM scratch
COPY --from=asm-builder /src/build/asm-llm /asm-llm
COPY --from=go-builder /server /server
COPY model.asmbin /model.asmbin

ENV THREADS=4
EXPOSE 8080
ENTRYPOINT ["/server"]
