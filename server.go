package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"sync"
	"time"
)

var (
	mu         sync.Mutex
	modelName  = "qwen3:0.6b-asm"
	numThreads = getEnv("THREADS", "4")
)

func getEnv(k, fallback string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return fallback
}

// --- Ollama Structs ---
type OllamaMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type OllamaOptions struct {
	NumPredict  int     `json:"num_predict"`
	Temperature float64 `json:"temperature"`
}

type OllamaReq struct {
	Model    string          `json:"model"`
	Prompt   string          `json:"prompt"`
	System   string          `json:"system"`
	Messages []OllamaMessage `json:"messages"`
	Stream   *bool           `json:"stream"`
	Options  OllamaOptions   `json:"options"`
}

type OllamaResp struct {
	Model     string         `json:"model"`
	CreatedAt string         `json:"created_at"`
	Response  string         `json:"response,omitempty"`
	Message   *OllamaMessage `json:"message,omitempty"`
	Done      bool           `json:"done"`
}

// --- Legacy Structs (/v1/generate) ---
type LegacyReq struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
}

func buildChatML(system string, messages []OllamaMessage, prompt string) string {
	var sb strings.Builder
	if system != "" {
		sb.WriteString("<|im_start|>system\n" + system + "<|im_end|>\n")
	}
	if len(messages) > 0 {
		for _, m := range messages {
			sb.WriteString("<|im_start|>" + m.Role + "\n" + m.Content + "<|im_end|>\n")
		}
	} else if prompt != "" {
		sb.WriteString("<|im_start|>user\n" + prompt + "<|im_end|>\n")
	}
	sb.WriteString("<|im_start|>assistant\n")
	return sb.String()
}

func handleOllama(w http.ResponseWriter, r *http.Request, isChat bool) {
	if r.Method != http.MethodPost {
		http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
		return
	}

	var req OllamaReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}

	stream := true // Ollama mặc định stream: true nếu client không truyền
	if req.Stream != nil {
		stream = *req.Stream
	}

	maxTokens := 256
	if req.Options.NumPredict > 0 {
		maxTokens = req.Options.NumPredict
	}

	fullPrompt := buildChatML(req.System, req.Messages, req.Prompt)

	mu.Lock()
	defer mu.Unlock()

	cmd := exec.Command("/asm-llm",
		"--model", "/model.asmbin",
		"--prompt", fullPrompt,
		"--max-tokens", strconv.Itoa(maxTokens),
		"--threads", numThreads,
	)

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}
	if err := cmd.Start(); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
		return
	}

	mName := req.Model
	if mName == "" {
		mName = modelName
	}

	if stream {
		w.Header().Set("Content-Type", "application/x-ndjson")
		flusher, _ := w.(http.Flusher)
		reader := bufio.NewReader(stdout)
		buf := make([]byte, 64)

		for {
			n, readErr := reader.Read(buf)
			if n > 0 {
				chunk := string(buf[:n])
				resp := OllamaResp{
					Model:     mName,
					CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
					Done:      false,
				}
				if isChat {
					resp.Message = &OllamaMessage{Role: "assistant", Content: chunk}
				} else {
					resp.Response = chunk
				}
				b, _ := json.Marshal(resp)
				w.Write(append(b, '\n'))
				if flusher != nil {
					flusher.Flush()
				}
			}
			if readErr != nil {
				break
			}
		}
		cmd.Wait()

		finalResp := OllamaResp{
			Model:     mName,
			CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
			Done:      true,
		}
		if isChat {
			finalResp.Message = &OllamaMessage{Role: "assistant", Content: ""}
		}
		b, _ := json.Marshal(finalResp)
		w.Write(append(b, '\n'))
		if flusher != nil {
			flusher.Flush()
		}
		return
	}

	// Non-stream mode ("stream": false)
	outBytes, _ := io.ReadAll(stdout)
	cmd.Wait()
	text := strings.TrimSpace(string(outBytes))

	resp := OllamaResp{
		Model:     mName,
		CreatedAt: time.Now().UTC().Format(time.RFC3339Nano),
		Done:      true,
	}
	if isChat {
		resp.Message = &OllamaMessage{Role: "assistant", Content: text}
	} else {
		resp.Response = text
	}
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(resp)
}

func handleLegacyGenerate(w http.ResponseWriter, r *http.Request) {
	var req LegacyReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 128
	}
	mu.Lock()
	defer mu.Unlock()

	out, _ := exec.Command("/asm-llm",
		"--model", "/model.asmbin",
		"--prompt", buildChatML("", nil, req.Prompt),
		"--max-tokens", strconv.Itoa(req.MaxTokens),
		"--threads", numThreads,
	).Output()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"output": strings.TrimSpace(string(out))})
}

func main() {
	// Healthcheck mặc định của Ollama client
	http.HandleFunc("/", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/" {
			fmt.Fprint(w, "Ollama is running")
			return
		}
		http.NotFound(w, r)
	})

	http.HandleFunc("/api/version", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"version":"0.6.0"}`)
	})

	// Danh sách model để Open WebUI / client tự nhận diện
	http.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"models":[{"name":"%s","model":"%s","size":641204224,"details":{"family":"qwen3","parameter_size":"0.6B","quantization_level":"Q8_0"}}]}`, modelName, modelName)
	})

	http.HandleFunc("/api/generate", func(w http.ResponseWriter, r *http.Request) {
		handleOllama(w, r, false)
	})

	http.HandleFunc("/api/chat", func(w http.ResponseWriter, r *http.Request) {
		handleOllama(w, r, true)
	})

	http.HandleFunc("/v1/generate", handleLegacyGenerate)

	http.ListenAndServe(":8080", nil)
}
