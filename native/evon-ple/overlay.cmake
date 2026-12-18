# Compile only the PLE bridge and Splash's SSD readers with C++20.
add_library(evon_ple OBJECT
  ${CMAKE_CURRENT_LIST_DIR}/evon_ple.cpp
  ${CMAKE_CURRENT_LIST_DIR}/splash/model/SparseRowStore.cpp
  ${CMAKE_CURRENT_LIST_DIR}/splash/model/SsdReaders.cpp
  ${CMAKE_CURRENT_LIST_DIR}/splash/model/WeightSource.cpp)
target_compile_features(evon_ple PRIVATE cxx_std_20)
target_include_directories(evon_ple PRIVATE ${CMAKE_CURRENT_LIST_DIR}/splash)
target_include_directories(llama PRIVATE ${CMAKE_CURRENT_LIST_DIR})
target_link_libraries(llama PRIVATE evon_ple)
target_sources(llama PRIVATE ${CMAKE_CURRENT_LIST_DIR}/evon_experts.cpp)
