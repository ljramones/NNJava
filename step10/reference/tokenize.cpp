#include "ggml-backend.h"
#include "llama.h"
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
constexpr int prompt_size = 4096, decode_steps = 128, width = 128256;


void require(bool ok, const std::string & reason) {
    if (!ok) throw std::runtime_error(reason);
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const fs::path & text_path) {
    std::ifstream src(text_path);
    require(src.good(), "could not read prompt");
    std::string text{std::istreambuf_iterator<char>(src), {}};
    int count = llama_tokenize(vocab, text.data(), int(text.size()), nullptr, 0, true, false);
    require(count < 0 && count != INT32_MIN, "tokenizer did not produce fixture size");
    std::vector<llama_token> ids(-count);
    count = llama_tokenize(vocab, text.data(), int(text.size()), ids.data(), int(ids.size()), true, false);
    require(count == int(ids.size()) && count >= prompt_size + decode_steps, "prompt is too short");
    ids.resize(prompt_size + decode_steps);
    require(ids.front() == llama_vocab_bos(vocab) && ids.front() == 128000, "checkpoint BOS mismatch");
    for (llama_token t : ids) require(t >= 0 && t < width && !llama_vocab_is_eog(vocab, t), "invalid input ID");
    return ids;
}


int main(int argc, char ** argv) {
    if (argc != 4) { std::cerr << "usage: tokenize CHECKPOINT UTF8-TEXT IDS-CSV\n"; return 2; }
    try {
        require(ggml_backend_load("/opt/homebrew/opt/ggml/libexec/libggml-cpu-apple_m4.so") != nullptr, "CPU backend unavailable");
        auto params = llama_model_default_params();
        params.n_gpu_layers = 0;
        params.vocab_only = true;
        auto model = llama_model_load_from_file(argv[1], params);
        require(model != nullptr, "vocabulary load failed");
        auto ids = tokenize(llama_model_get_vocab(model), argv[2]);
        std::ofstream out(argv[3]); out.exceptions(std::ios::failbit | std::ios::badbit);
        out << "position,input_token\n";
        for (size_t i = 0; i < ids.size(); ++i) out << i << ',' << ids[i] << '\n';
        out.close(); llama_model_free(model);
    } catch (const std::exception & ex) { std::cerr << ex.what() << '\n'; return 1; }
}
