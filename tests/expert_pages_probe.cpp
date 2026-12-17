#include <sys/mman.h>
#include <unistd.h>

#include <cassert>
#include <cstdio>

#include "expert_pages.h"

int main() {
  // Use an untouched sparse file, not a global purge or a user's model.
  const size_t page = getpagesize();
  auto* file = std::tmpfile();
  assert(file && ftruncate(fileno(file), 32 * page) == 0);
  void* address = mmap(nullptr, 32 * page, PROT_READ, MAP_PRIVATE, fileno(file), 0);
  assert(address != MAP_FAILED);
  const evon::Span range{reinterpret_cast<uintptr_t>(address), 32 * page};
  using evon::PageResult;
  assert(evon::InspectPages(range, page) == PageResult::kCold);
  assert(evon::AdviseCold(range, page) == PageResult::kAdvised);
  auto* data = static_cast<volatile const char*>(address);
  for (size_t i = 0; i < range.size; i += page) assert(data[i] == 0);
  assert(evon::InspectPages(range, page) == PageResult::kResident);
  assert(evon::AdviseCold(range, page) == PageResult::kResident);
  assert(evon::AdviseCold({range.first + 1, page}, page) == PageResult::kError);
  assert(evon::AdviseCold({range.first, page * 1025}, page) == PageResult::kError);
  assert(munmap(address, range.size) == 0);
  assert(std::fclose(file) == 0);

  // A cold tail beyond the first mincore chunk cannot count as a warm model.
  const size_t bytes = 1025 * page;
  auto* large = static_cast<char*>(mmap(nullptr, bytes, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANON, -1, 0));
  assert(large != MAP_FAILED);
  const evon::Span whole{reinterpret_cast<uintptr_t>(large), bytes};
  for (size_t i = 0; i < bytes - page; i += page) large[i] = 1;
  assert(evon::InspectPages(whole, page) == PageResult::kCold);
  assert(evon::SamplePages(whole, page) == PageResult::kCold);
  large[bytes - page] = 1;
  assert(evon::InspectPages(whole, page) == PageResult::kResident);
  assert(evon::SamplePages(whole, page) == PageResult::kResident);
  assert(evon::InspectPages({whole.first, bytes - 1}, page) == PageResult::kError);
  assert(munmap(large, bytes) == 0);
}
