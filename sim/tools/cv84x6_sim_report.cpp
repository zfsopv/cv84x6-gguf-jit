#include "../sim_timing.hpp"

#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace {

void print_usage(const char* prog) {
    std::cerr << "Usage: " << prog << " --json <report.json> [options]\n"
              << "Options:\n"
              << "  --json PATH             Input simulator JSON report file\n"
              << "  --lang zh|en            Output language (default: zh)\n"
              << "  --prefill-tokens N      Override prefill token count for TPS recalculation\n"
              << "  --decode-tokens N       Override decode token count for TPS recalculation\n"
              << "  --out-json PATH         Write normalized JSON summary to file\n"
              << "  -h, --help              Show this help\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string json_path;
    std::string out_json_path;
    std::string lang = "zh";
    uint64_t prefill_override = 0;
    uint64_t decode_override = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--json" || arg == "-i") && i + 1 < argc) {
            json_path = argv[++i];
        } else if (arg == "--lang" && i + 1 < argc) {
            lang = argv[++i];
        } else if ((arg == "--prefill-tokens" || arg == "--decode-tokens") && i + 1 < argc) {
            auto& n = (arg == "--prefill-tokens") ? prefill_override : decode_override;
            if (!cv84x6::sim::detail::parse_u64(argv[++i], n)) {
                std::cerr << "Invalid token count for " << arg << "\n";
                return 2;
            }
        } else if (arg == "--out-json" && i + 1 < argc) {
            out_json_path = argv[++i];
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown argument: " << arg << "\n";
            print_usage(argv[0]);
            return 2;
        }
    }

    if (json_path.empty()) {
        print_usage(argv[0]);
        return 2;
    }

    std::string text;
    if (!cv84x6::sim::detail::read_json_file(json_path, text)) {
        std::cerr << "ERROR: cannot open " << json_path << "\n";
        return 1;
    }

    cv84x6::sim::SimTimingSummary summary;
    std::string err;
    if (!cv84x6::sim::SimTimingEngine::from_json(text, summary, &err)) {
        std::cerr << "ERROR: failed to parse simulator JSON: " << err << "\n";
        return 1;
    }

    if (prefill_override > 0) {
        summary.prefill_tokens = prefill_override;
        if (summary.prefill_total_ms > 0.0) {
            summary.predicted_prefill_tps =
                static_cast<double>(summary.prefill_tokens) / (summary.prefill_total_ms * 1e-3);
        }
    }
    if (decode_override > 0) {
        summary.decode_tokens = decode_override;
        if (summary.decode_total_ms > 0.0) {
            summary.predicted_decode_tps =
                static_cast<double>(summary.decode_tokens) / (summary.decode_total_ms * 1e-3);
        }
    }

    if (!std::isfinite(summary.predicted_prefill_tps) || !std::isfinite(summary.predicted_decode_tps)) {
        std::cerr << "ERROR: throughput outside numeric range\n";
        return 1;
    }
    std::cout << cv84x6::sim::SimTimingEngine::format_report(summary, lang);
    if (!out_json_path.empty()) {
        std::ofstream ofs(out_json_path);
        if (!ofs.is_open()) {
            std::cerr << "ERROR: cannot write " << out_json_path << "\n";
            return 1;
        }
        ofs << cv84x6::sim::SimTimingEngine::to_json(summary);
        ofs.close();
        if (!ofs) {
            std::cerr << "ERROR: failed writing " << out_json_path << "\n";
            return 1;
        }
    }
    return 0;
}
