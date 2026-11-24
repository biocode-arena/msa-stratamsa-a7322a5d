#include <cstdlib>
#include <iostream>
#include <string>
#include "cluster_msa.hpp"
#include "fasta.hpp"
#include "thread_pool.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: stratamsa <in.fasta> <out.afa> [threads]\n";
        return 1;
    }

    const std::string in_path = argv[1];
    const std::string out_path = argv[2];
    int threads = 1;
    if (argc >= 4) {
        threads = std::atoi(argv[3]);
        if (threads < 1) threads = 1;
    }

    try {
        stratamsa::enable_ftz_daz();
        auto orig_seqs = stratamsa::read_fasta(in_path);
        auto dedup = stratamsa::deduplicate_sequences(orig_seqs);
        auto aligned_unique = stratamsa::run_stratamsa(dedup.unique_seqs, threads);
        stratamsa::write_afa(out_path, orig_seqs, dedup.orig_to_unique, aligned_unique);
    } catch (const std::exception& ex) {
        std::cerr << "StrataMSA error: " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
