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
}
