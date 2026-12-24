cmake_minimum_required (VERSION 3.18) #Usually the latest one you are using
project(
        My_Torch_Project
        VERSION 0.0
        DESCRIPTION "My Torch Project")

# --------- Optionally enable standards ---------
# ------------------ STANDARDS ------------------
enable_language(C)
enable_language(CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
include(CheckLanguage)

check_language(CUDA)

if (CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
endif()

# ------------------ Path Settings ------------------
set(MAIN_PATH "${CMAKE_SOURCE_DIR}")
set(CMAKE_PREFIX_PATH "${MAIN_PATH}/external/libtorch")
set(SRC "${MAIN_PATH}/src")
file(GLOB TRAIN_SRC
     "${SRC}/create_state.cpp"
     "${SRC}/mcts.cpp"
     "${SRC}/predictor.cpp"
     "${SRC}/train.cpp"
)

file(GLOB PLAY_SRC
     "${SRC}/create_state.cpp"
     "${SRC}/mcts.cpp"
     "${SRC}/play.cpp"
     "${SRC}/predictor.cpp"
)

# ------------------ Torch Settings ------------------
include_directories("${MAIN_PATH}/external/libtorch")
find_package(Torch REQUIRED)
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")

add_executable (train ${TRAIN_SRC})
target_include_directories(train PRIVATE ${SRC}/include)

add_executable (play ${PLAY_SRC})
target_include_directories(play PRIVATE ${SRC}/include)

# ------------------ CUDA Settings ------------------
if (CMAKE_CUDA_COMPILER_LOADED AND (CAFFE2_USE_CUDA OR TARGET torch_cuda))
  find_package(CUDAToolkit REQUIRED)
  set(CUDA_SOURCES "${SRC}")
  file(GLOB CUDA_SRC
     "${CUDA_SOURCES}/*.cu"
     "${SRC}/create_state_fast.cpp"
     "${SRC}/predictor_cuda.cpp"
  )
  add_library(cuda_uint64 STATIC ${CUDA_SRC})
  target_compile_features(cuda_uint64 PUBLIC cxx_std_20)
  target_compile_options(cuda_uint64 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-Werror>")
  target_include_directories(cuda_uint64 PUBLIC ${CUDA_SOURCES}/include)
  target_link_libraries(cuda_uint64 PUBLIC
      ${TORCH_LIBRARIES} CUDA::cudart
  )
  set_target_properties(cuda_uint64 PROPERTIES
      CUDA_SEPARABLE_COMPILATION ON
      CUDA_STANDARD 20
  )

  target_link_libraries(train PRIVATE ${TORCH_LIBRARIES} cuda_uint64)
  set_property(TARGET train
               PROPERTY CUDA_SEPARABLE_COMPILATION ON)
  target_compile_definitions(train PUBLIC HAS_CUDA)
  target_compile_options(train PRIVATE -Wall -Wextra -Wpedantic -Werror -g)

  target_link_libraries(play PRIVATE ${TORCH_LIBRARIES} cuda_uint64)
  set_property(TARGET play
               PROPERTY CUDA_SEPARABLE_COMPILATION ON)
  target_compile_definitions(play PUBLIC HAS_CUDA)
  target_compile_options(play PRIVATE -Wall -Wextra -Wpedantic -Werror -g)
else()
  target_link_libraries(train ${TORCH_LIBRARIES})
  target_compile_options(train PRIVATE -Wall -Wextra -Wpedantic -Werror -g)

  target_link_libraries(play ${TORCH_LIBRARIES})
  target_compile_options(play PRIVATE -Wall -Wextra -Wpedantic -Werror -g)
endif()

# ------------------ Tests ------------------
include(CTest)
set(TESTS_DIR "${MAIN_PATH}/tests")

function(add_chess_test TEST_NAME)
  add_executable(${TEST_NAME} ${ARGN})
  target_include_directories(${TEST_NAME} PRIVATE ${SRC}/include ${TESTS_DIR})
  target_link_libraries(${TEST_NAME} PRIVATE ${TORCH_LIBRARIES})
  target_compile_options(${TEST_NAME} PRIVATE -Wall -Wextra -Wpedantic -Werror -g)
endfunction()

add_chess_test(test_movegen ${TESTS_DIR}/test_movegen.cpp)
add_chess_test(test_state_cpu ${TESTS_DIR}/test_state_cpu.cpp ${SRC}/create_state.cpp)

if (TARGET cuda_uint64)
  add_chess_test(test_state_fast
      ${TESTS_DIR}/test_state_fast.cpp ${SRC}/create_state.cpp)
  add_chess_test(test_predictor
      ${TESTS_DIR}/test_predictor.cpp ${SRC}/create_state.cpp ${SRC}/predictor.cpp)
  add_chess_test(test_mcts
      ${TESTS_DIR}/test_mcts.cpp ${SRC}/create_state.cpp ${SRC}/predictor.cpp
      ${SRC}/mcts.cpp)

  foreach(tgt test_state_fast test_predictor test_mcts)
    set_property(TARGET ${tgt} PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(${tgt} PRIVATE HAS_CUDA)
    target_link_libraries(${tgt} PRIVATE cuda_uint64)
  endforeach()
else()
  add_chess_test(test_predictor
      ${TESTS_DIR}/test_predictor.cpp ${SRC}/create_state.cpp ${SRC}/predictor.cpp)
  add_chess_test(test_mcts
      ${TESTS_DIR}/test_mcts.cpp ${SRC}/create_state.cpp ${SRC}/predictor.cpp
      ${SRC}/mcts.cpp)
endif()

if (BUILD_TESTING)
  find_package(Threads REQUIRED)
  add_executable(test_queue ${TESTS_DIR}/test_queue.cpp)
  target_include_directories(test_queue PRIVATE ${SRC}/include)
  target_link_libraries(test_queue PRIVATE Threads::Threads)
  add_test(NAME queue COMMAND test_queue)
  set_tests_properties(queue PROPERTIES TIMEOUT 10)

  add_chess_test(test_search ${TESTS_DIR}/test_search.cpp
      ${SRC}/create_state.cpp ${SRC}/mcts.cpp ${SRC}/predictor.cpp)
  add_chess_test(search_bench ${TESTS_DIR}/search_bench.cpp
      ${SRC}/create_state.cpp ${SRC}/mcts.cpp ${SRC}/predictor.cpp)
  if (TARGET cuda_uint64)
    set_property(TARGET search_bench PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(search_bench PRIVATE HAS_CUDA)
    target_link_libraries(search_bench PRIVATE cuda_uint64)
  endif()
  add_test(NAME search_invariants COMMAND test_search)
  add_test(NAME search_puzzles COMMAND search_bench puzzles
      ${TESTS_DIR}/puzzles.csv --sims 100 --require-mate1)
  add_test(NAME search_matches COMMAND search_bench matches
      ${MAIN_PATH}/tools/elo_smoke_openings.epd --stub hash --pairs 2 --sims 16 --max-plies 8)
  set_tests_properties(search_invariants search_puzzles search_matches PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1" TIMEOUT 120)

  add_chess_test(test_blind_encoder ${TESTS_DIR}/test_blind_encoder.cpp
      ${SRC}/create_state.cpp)
  add_chess_test(test_blind_predictor ${TESTS_DIR}/test_blind_predictor.cpp
      ${SRC}/create_state.cpp ${SRC}/predictor.cpp)
  add_chess_test(test_blind_search ${TESTS_DIR}/test_blind_search.cpp
      ${SRC}/create_state.cpp ${SRC}/predictor.cpp ${SRC}/mcts.cpp)
  add_chess_test(test_blind_model ${TESTS_DIR}/test_blind_model.cpp)
  if (TARGET cuda_uint64)
    set_property(TARGET test_blind_encoder PROPERTY CUDA_SEPARABLE_COMPILATION ON)
    target_compile_definitions(test_blind_encoder PRIVATE HAS_CUDA)
    target_link_libraries(test_blind_encoder PRIVATE cuda_uint64)
  endif()

  foreach(suite encoder predictor search model)
    add_test(NAME blind_${suite} COMMAND test_blind_${suite})
    set_tests_properties(blind_${suite} PROPERTIES
        ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1" TIMEOUT 60)
  endforeach()

  add_test(NAME movegen COMMAND test_movegen)
  add_test(NAME state_cpu COMMAND test_state_cpu)
  add_test(NAME predictor_cpu COMMAND test_predictor cpu)
  add_test(NAME mcts_cpu COMMAND test_mcts cpu)
  add_test(NAME training_smoke COMMAND bash "${TESTS_DIR}/run_smoke.sh"
      "$<TARGET_FILE:train>" "$<TARGET_FILE:play>")
  set_tests_properties(predictor_cpu mcts_cpu training_smoke PROPERTIES
      ENVIRONMENT "OMP_NUM_THREADS=1;MKL_NUM_THREADS=1" TIMEOUT 120)
  if (TARGET test_state_fast)
    add_test(NAME state_fast COMMAND test_state_fast)
    add_test(NAME predictor_gpu COMMAND test_predictor gpu)
    add_test(NAME predictor_gpu_serial COMMAND test_predictor gpu)
    add_test(NAME predictor_gpu_graph COMMAND test_predictor gpu)
    add_test(NAME mcts_gpu COMMAND test_mcts gpu)
    set_tests_properties(predictor_gpu PROPERTIES
        ENVIRONMENT "PREDICTOR_PIPELINE=1;PREDICTOR_BATCH_SIZE=4;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
    set_tests_properties(predictor_gpu_serial PROPERTIES
        ENVIRONMENT "PREDICTOR_PIPELINE=0;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
    set_tests_properties(predictor_gpu_graph PROPERTIES
        ENVIRONMENT "PREDICTOR_PIPELINE=1;PREDICTOR_BATCH_SIZE=4;PREDICTOR_CUDA_GRAPH=1;OMP_NUM_THREADS=1;MKL_NUM_THREADS=1")
    set_tests_properties(state_fast predictor_gpu predictor_gpu_serial predictor_gpu_graph mcts_gpu PROPERTIES
        SKIP_RETURN_CODE 77 TIMEOUT 120)
  endif()
endif()
