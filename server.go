package main

import (
	"bytes"
	"encoding/json"
	"net/http"
	"os"
	"os/exec"
	"strconv"
)

type Req struct {
	Prompt    string `json:"prompt"`
	MaxTokens int    `json:"max_tokens"`
}

type Resp struct {
	Output string `json:"output"`
	Error  string `json:"error,omitempty"`
}

func main() {
	threads := os.Getenv("THREADS")
	if threads == "" {
		threads = "4"
	}

	http.HandleFunc("/v1/generate", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "Method not allowed", http.StatusMethodNotAllowed)
			return
		}

		var req Req
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil || req.Prompt == "" {
			http.Error(w, "Invalid JSON or empty prompt", http.StatusBadRequest)
			return
		}
		if req.MaxTokens <= 0 {
			req.MaxTokens = 256
		}

		cmd := exec.Command("/asm-llm",
			"-m", "/model.asmbin",
			"-p", req.Prompt,
			"-n", strconv.Itoa(req.MaxTokens),
			"-t", threads,
		)
		var out, stderr bytes.Buffer
		cmd.Stdout = &out
		cmd.Stderr = &stderr

		w.Header().Set("Content-Type", "application/json")
		if err := cmd.Run(); err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(Resp{Error: stderr.String()})
			return
		}

		json.NewEncoder(w).Encode(Resp{Output: out.String()})
	})

	http.ListenAndServe(":8080", nil)
}
