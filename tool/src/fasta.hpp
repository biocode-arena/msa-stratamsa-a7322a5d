#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace stratamsa {

// Alphabet mapping:
// 0..19: A R N D C Q E G H I L K M F P S T W Y V
// 20: B (D/N), 21: Z (E/Q), 22: J (I/L), 23: X (unknown/other)
constexpr int NUM_STD_AA = 20;
constexpr int NUM_ALPHA = 24;

inline uint8_t char_to_aa(char c) {
    switch (std::toupper(static_cast<unsigned char>(c))) {
        case 'A': return 0;
        case 'R': return 1;
        case 'N': return 2;
        case 'D': return 3;
        case 'C': return 4;
        case 'Q': return 5;
        case 'E': return 6;
        case 'G': return 7;
        case 'H': return 8;
        case 'I': return 9;
        case 'L': return 10;
        case 'K': return 11;
        case 'M': return 12;
        case 'F': return 13;
        case 'P': return 14;
        case 'S': return 15;
        case 'T': return 16;
        case 'W': return 17;
        case 'Y': return 18;
        case 'V': return 19;
        case 'U': return 4;   // Selenocysteine -> C for scoring
        case 'O': return 11;  // Pyrrolysine -> K for scoring
        case 'B': return 20;  // D or N
        case 'Z': return 21;  // E or Q
        case 'J': return 22;  // I or L
        default:  return 23;  // X / unknown
    }
}

inline bool is_qscore_gap(char c) {
    return c == '-' || c == '~' || c == '.' || c == '+' || c == '#';
}

struct Sequence {
    std::string header;       // Full header text after '>'
    std::string raw;          // Exact ungapped uppercased characters
    std::vector<uint8_t> enc; // Encoded alphabet 0..23
};

inline std::vector<Sequence> read_fasta(const std::string& path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Cannot open input FASTA: " + path);
    }
    std::vector<Sequence> seqs;
    std::string line;
    bool in_seq = false;
    while (std::getline(in, line)) {
        // Strip trailing CR/whitespace
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n' ||
                                 line.back() == ' ' || line.back() == '\t')) {
            line.pop_back();
        }
        size_t start = 0;
        while (start < line.size() && (line[start] == ' ' || line[start] == '\t')) {
            ++start;
        }
        if (start == line.size()) continue;
        if (line[start] == '>') {
            Sequence s;
            s.header = line.substr(start + 1);
            seqs.push_back(std::move(s));
            in_seq = true;
        } else {
            if (!in_seq) {
                throw std::runtime_error("FASTA sequence data before first header");
            }
            auto& cur = seqs.back();
            for (size_t i = start; i < line.size(); ++i) {
                unsigned char uc = static_cast<unsigned char>(line[i]);
                if (std::isspace(uc)) continue;
                char c = static_cast<char>(uc);
                if (is_qscore_gap(c)) continue;
                char upper = static_cast<char>(std::toupper(uc));
                cur.raw.push_back(upper);
                cur.enc.push_back(char_to_aa(upper));
            }
        }
    }
    if (seqs.empty()) {
        throw std::runtime_error("Empty FASTA file: " + path);
    }
    return seqs;
}

struct DedupResult {
    std::vector<Sequence> unique_seqs;
    std::vector<int> orig_to_unique;
    std::vector<int> dup_counts;
};

inline DedupResult deduplicate_sequences(const std::vector<Sequence>& orig) {
    DedupResult res;
    res.orig_to_unique.resize(orig.size());
    std::unordered_map<std::string, int> seen;
    seen.reserve(orig.size() * 2);
    for (size_t i = 0; i < orig.size(); ++i) {
        auto it = seen.find(orig[i].raw);
        if (it == seen.end()) {
            int uid = static_cast<int>(res.unique_seqs.size());
            seen.emplace(orig[i].raw, uid);
            res.unique_seqs.push_back(orig[i]);
            res.dup_counts.push_back(1);
            res.orig_to_unique[i] = uid;
        } else {
            res.orig_to_unique[i] = it->second;
            res.dup_counts[it->second]++;
        }
    }
    return res;
}

inline void write_afa(const std::string& path,
                      const std::vector<Sequence>& orig,
                      const std::vector<int>& orig_to_unique,
                      const std::vector<std::string>& aligned_unique) {
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Cannot open output AFA: " + path);
    }
    constexpr size_t WRAP = 80;
    for (size_t i = 0; i < orig.size(); ++i) {
        out << '>' << orig[i].header << '\n';
        const std::string& row = aligned_unique[orig_to_unique[i]];
        for (size_t pos = 0; pos < row.size(); pos += WRAP) {
            size_t len = std::min(WRAP, row.size() - pos);
            out.write(row.data() + pos, static_cast<std::streamsize>(len));
            out.put('\n');
        }
    }
    if (!out) {
        throw std::runtime_error("Error writing output AFA: " + path);
    }
}

} // namespace stratamsa
