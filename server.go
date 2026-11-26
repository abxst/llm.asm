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
	Model              string         `json:"model"`
	CreatedAt          string         `json:"created_at"`
	Response           string         `json:"response,omitempty"`
	Message            *OllamaMessage `json:"message,omitempty"`
	Done               bool           `json:"done"`
	DoneReason         string         `json:"done_reason,omitempty"`
	TotalDuration      int64          `json:"total_duration,omitempty"`
	LoadDuration       int64          `json:"load_duration,omitempty"`
	PromptEvalCount    int            `json:"prompt_eval_count,omitempty"`
	PromptEvalDuration int64          `json:"prompt_eval_duration,omitempty"`
	EvalCount          int            `json:"eval_count,omitempty"`
	EvalDuration       int64          `json:"eval_duration,omitempty"`
}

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
	// Pre-fill thẻ <think> rỗng để Qwen3 trả lời thẳng, không tốn token suy luận
	sb.WriteString("<|im_start|>assistant\n<think>\n\n</think>\n\n")
	return sb.String()
}

func cleanOutput(raw string) string {
	if idx := strings.Index(raw, "</think>"); idx != -1 {
		raw = raw[idx+len("</think>"):]
	}
	raw = strings.ReplaceAll(raw, "<|im_end|>", "")
	raw = strings.ReplaceAll(raw, "<|endoftext|>", "")
	return strings.TrimSpace(raw)
}

func buildArgs(fullPrompt string, maxTokens int, temp float64) []string {
	args := []string{
		"-m", "/model.asmbin",
		"-p", fullPrompt,
		"-n", strconv.Itoa(maxTokens),
		"-t", numThreads,
		"--raw", // Vì buildChatML đã tự bọc chuẩn ChatML Qwen3 đầy đủ system + lịch sử chat
	}
	if temp > 0 {
		args = append(args, "--temp", fmt.Sprintf("%.2f", temp))
	}
	return args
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

	stream := true
	if req.Stream != nil {
		stream = *req.Stream
	}

	maxTokens := 512
	if req.Options.NumPredict > 0 {
		maxTokens = req.Options.NumPredict
	}

	fullPrompt := buildChatML(req.System, req.Messages, req.Prompt)

	mu.Lock()
	defer mu.Unlock()

	startTime := time.Now()
	cmd := exec.Command("/asm-llm", buildArgs(fullPrompt, maxTokens, req.Options.Temperature)...)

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
		runeCount := 0

		for {
			rn, _, readErr := reader.ReadRune()
			if readErr != nil {
				break
			}
			runeCount++
			chunk := string(rn)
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
		cmd.Wait()

		totalDur := time.Since(startTime).Nanoseconds()
		estTokens := max(1, runeCount/4)
		finalResp := OllamaResp{
			Model:              mName,
			CreatedAt:          time.Now().UTC().Format(time.RFC3339Nano),
			Done:               true,
			DoneReason:         "stop",
			TotalDuration:      totalDur,
			LoadDuration:       10_000_000,
			PromptEvalCount:    max(1, len(fullPrompt)/4),
			PromptEvalDuration: totalDur / 5,
			EvalCount:          estTokens,
			EvalDuration:       (totalDur * 4) / 5,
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

	// Non-stream mode ("stream": false) - chế độ semi-zalo-ai sử dụng
	outBytes, _ := io.ReadAll(stdout)
	cmd.Wait()
	text := cleanOutput(string(outBytes))
	totalDur := time.Since(startTime).Nanoseconds()
	estTokens := max(1, len([]rune(text))/4)

	resp := OllamaResp{
		Model:              mName,
		CreatedAt:          time.Now().UTC().Format(time.RFC3339Nano),
		Done:               true,
		DoneReason:         "stop",
		TotalDuration:      totalDur,
		LoadDuration:       10_000_000,
		PromptEvalCount:    max(1, len(fullPrompt)/4),
		PromptEvalDuration: totalDur / 5,
		EvalCount:          estTokens,
		EvalDuration:       (totalDur * 4) / 5,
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

	out, _ := exec.Command("/asm-llm", buildArgs(buildChatML("", nil, req.Prompt), req.MaxTokens, 0)...).Output()

	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(map[string]string{"output": cleanOutput(string(out))})
}

func main() {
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

	http.HandleFunc("/api/tags", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprintf(w, `{"models":[{"name":"%s","model":"%s","modified_at":"2026-11-26T00:00:00Z","size":641204224,"digest":"sha256:0000000000000000000000000000000000000000000000000000000000000000","details":{"parent_model":"","format":"asmbin","family":"qwen3","families":["qwen3"],"parameter_size":"0.6B","quantization_level":"Q8_0"}}]}`, modelName, modelName)
	})

	http.HandleFunc("/api/show", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		fmt.Fprint(w, `{"modelfile":"FROM qwen3:0.6b-asm","parameters":"num_ctx 2048","template":"{{ .Prompt }}","details":{"parent_model":"","format":"asmbin","family":"qwen3","families":["qwen3"],"parameter_size":"0.6B","quantization_level":"Q8_0"}}`)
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
