/*
Copyright 2026 The llm-d Authors.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
*/

package groupscheduler

import (
	"testing"

	"github.com/stretchr/testify/require"

	fwkrequest "github.com/llm-d/llm-d-router/pkg/epp/framework/common/request"
	fwkrh "github.com/llm-d/llm-d-router/pkg/epp/framework/interface/requesthandling"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/openai"
	"github.com/llm-d/llm-d-router/pkg/epp/framework/plugins/requesthandling/parsers/vllmhttp"
)

func TestCarriedPromptTokens(t *testing.T) {
	tests := []struct {
		name     string
		path     string
		body     string
		parsed   *fwkrequest.InferenceRequestBody
		wantIDs  [][]uint32
		wantSalt string
	}{
		{
			name:     "chat_with_prompt_token_ids",
			path:     "/v1/chat/completions",
			body:     `{"model":"m","cache_salt":"s","messages":[{"role":"user","content":"hi"}],"kv_transfer_params":{"prompt_token_ids":[1,2,3]}}`,
			wantIDs:  [][]uint32{{1, 2, 3}},
			wantSalt: "s",
		},
		{
			name: "chat_without_prompt_token_ids",
			path: "/v1/chat/completions",
			body: `{"model":"m","messages":[{"role":"user","content":"hi"}]}`,
		},
		{
			name: "chat_with_an_image_carries_none",
			path: "/v1/chat/completions",
			body: `{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}],` +
				`"kv_transfer_params":{"prompt_token_ids":[1,2,3]}}`,
		},
		{
			name:    "completions_token_array",
			path:    "/v1/completions",
			body:    `{"model":"m","prompt":[4,5,6]}`,
			wantIDs: [][]uint32{{4, 5, 6}},
		},
		{
			name:     "generate_token_ids",
			path:     "/inference/v1/generate",
			body:     `{"model":"m","cache_salt":"g","token_ids":[7,8]}`,
			wantIDs:  [][]uint32{{7, 8}},
			wantSalt: "g",
		},
		{
			name:    "tokenized_body_is_used_as_it_is",
			parsed:  &fwkrequest.InferenceRequestBody{TokenizedRequest: fwkrequest.NewTokenizedRequest([][]uint32{{9}})},
			wantIDs: [][]uint32{{9}},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body := tt.parsed
			if body == nil {
				var parser fwkrh.Parser = openai.NewOpenAIParser()
				if tt.path == "/inference/v1/generate" {
					parser = vllmhttp.NewVllmHTTPParser()
				}
				result, err := parser.ParseRequest(t.Context(), []byte(tt.body), map[string]string{":path": tt.path})
				require.NoError(t, err)
				body = result.Body
			}
			got := carriedPromptTokens(body)
			if tt.wantIDs == nil {
				require.Nil(t, got)
				return
			}
			require.NotNil(t, got)
			var ids [][]uint32
			for _, p := range got.Prompts {
				ids = append(ids, p.TokenIDs)
			}
			require.Equal(t, tt.wantIDs, ids)
			require.Equal(t, tt.wantSalt, got.CacheSalt)
		})
	}
}
