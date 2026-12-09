#pragma once

#include "core/words/data/preparation.h"
#include "core/words/data/text_profile.h"
#include "core/words/error.h"

#include <condition_variable>
#include <deque>
#include <exception>
#include <istream>
#include <memory>
#include <mutex>
#include <stop_token>
#include <thread>
#include <utility>
#include <vector>

namespace Words::PreparationDetail {

constexpr std::size_t MaxBlockBytes = 256 * 1024;
constexpr std::size_t MaxBlockFragments = 4096;

inline void CheckTextRead(const std::istream& input) {
    if (input.bad() || !input.eof()) {
        throw IoError("Failed while reading the text corpus");
    }
}

template<class Consume>
void ScanText(std::istream& input, TextProfile profile, PreparationReporter& reporter,
              bool reportProgress, Consume consume) {
    std::string word;
    if (!reportProgress) {
        TextTokenReader tokens(input, profile);
        while (tokens.next(word)) {
            consume(word);
        }
        CheckTextRead(input);
        return;
    }

    TextFragmentTokenizer tokenizer(profile);
    std::uint64_t tokenCount = 0;
    std::size_t blockBytes = 0;
    std::size_t blockFragments = 0;
    auto position = reporter.position(input);
    reporter.processed(0, position);
    bool first = true;
    std::string fragment;
    while (input >> fragment) {
        tokenizer.reset(fragment, first);
        first = false;
        while (tokenizer.next(word)) {
            consume(word);
            ++tokenCount;
        }
        blockBytes += fragment.size();
        if (++blockFragments == MaxBlockFragments || blockBytes >= MaxBlockBytes) {
            position = reporter.position(input);
            reporter.processed(tokenCount, position);
            blockBytes = 0;
            blockFragments = 0;
        }
    }
    CheckTextRead(input);
    reporter.processed(tokenCount, reporter.position(input), true);
}

// One coordinator owns the streams and the ordered pending queue. Workers only
// touch the block they have taken and publish its result under the mutex.
template<class Result, class Process, class Consume>
void ProcessTextBlocks(std::istream& input, TextProfile profile, std::size_t threadCount,
                       PreparationReporter& reporter, Process process, Consume consume) {
    struct Block {
        std::vector<std::string> fragments;
        bool first = false;
        bool ready = false;
        std::optional<std::uint64_t> position;
        std::uint64_t tokens = 0;
        Result result;
    };

    std::mutex mutex;
    std::condition_variable_any changed;
    std::exception_ptr failure;
    std::stop_source stop;
    std::deque<Block*> jobs;
    std::deque<std::unique_ptr<Block>> pending;
    std::vector<std::jthread> workers;
    workers.reserve(threadCount);

    auto worker = [&] {
        try {
            TextFragmentTokenizer tokenizer(profile, LemmaCacheLimit / threadCount);
            std::string word;
            const auto stopping = stop.get_token();
            while (!stopping.stop_requested()) {
                Block* block = nullptr;
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, stopping, [&] { return failure || !jobs.empty(); });
                    if (stopping.stop_requested() || failure) {
                        return;
                    }
                    block = jobs.front();
                    jobs.pop_front();
                }

                bool first = block->first;
                for (auto& fragment : block->fragments) {
                    if (stopping.stop_requested()) {
                        return;
                    }
                    if (profile == TextProfile::Raw) {
                        process(block->result, fragment);
                        ++block->tokens;
                        continue;
                    }
                    tokenizer.reset(fragment, first);
                    first = false;
                    while (tokenizer.next(word)) {
                        process(block->result, word);
                        ++block->tokens;
                    }
                }
                block->fragments.clear();
                {
                    std::lock_guard lock(mutex);
                    block->ready = true;
                }
                changed.notify_all();
            }
        } catch (...) {
            {
                std::lock_guard lock(mutex);
                if (!failure) {
                    failure = std::current_exception();
                }
            }
            changed.notify_all();
        }
    };

    try {
        for (std::size_t i = 0; i < threadCount; ++i) {
            workers.emplace_back(worker);
        }

        bool first = true;
        bool exhausted = false;
        std::uint64_t tokenCount = 0;
        reporter.processed(0, reporter.position(input));
        while (!exhausted || !pending.empty()) {
            while (!exhausted && pending.size() < 2 * threadCount) {
                auto block = std::make_unique<Block>();
                std::size_t bytes = 0;
                std::string fragment;
                while (block->fragments.size() < MaxBlockFragments && bytes < MaxBlockBytes) {
                    if (!(input >> fragment)) {
                        CheckTextRead(input);
                        exhausted = true;
                        break;
                    }
                    bytes += fragment.size();
                    block->fragments.push_back(std::move(fragment));
                }
                if (block->fragments.empty()) {
                    break;
                }
                block->first = std::exchange(first, false);
                block->position = reporter.position(input);
                pending.push_back(std::move(block));
                {
                    std::lock_guard lock(mutex);
                    if (failure) {
                        std::rethrow_exception(failure);
                    }
                    jobs.push_back(pending.back().get());
                }
                changed.notify_one();
            }

            if (!pending.empty()) {
                auto& block = pending.front();
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return failure || block->ready; });
                    if (failure) {
                        std::rethrow_exception(failure);
                    }
                }
                consume(block->result);
                tokenCount += block->tokens;
                reporter.processed(tokenCount, block->position);
                pending.pop_front();
            }
        }
        reporter.processed(tokenCount, reporter.position(input), true);
    } catch (...) {
        stop.request_stop();
        throw;
    }
    stop.request_stop();
}

}  // namespace Words::PreparationDetail
