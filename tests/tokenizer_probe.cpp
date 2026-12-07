// Read UTF-8 lines from stdin. Print one JSON token-ID array per line.
#include "llama.h"
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 2) return 1;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    auto *model = llama_model_load_from_file(argv[1], params);
    if (!model) return 2;
    auto *vocab = llama_model_get_vocab(model);
    for (std::string line; std::getline(std::cin, line);) {
        std::vector<llama_token> ids(line.size() + 1);
        const int n = llama_tokenize(vocab, line.data(), line.size(), ids.data(), ids.size(), false, false);
        if (n < 0) return 3;
        std::cout << '[';
        for (int i = 0; i < n; ++i) std::cout << (i ? "," : "") << ids[i];
        std::cout << "]\n";
    }
    llama_model_free(model);
}
