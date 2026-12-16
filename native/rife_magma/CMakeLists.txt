cmake_minimum_required(VERSION 3.18)
project(rife_magma LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_VISIBILITY_INLINES_HIDDEN ON)

if(NOT DEFINED NCNN_SRC_DIR OR NOT EXISTS "${NCNN_SRC_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "Pass -DNCNN_SRC_DIR=/path/to/ncnn (with glslang submodule)")
endif()

set(RIFE_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/rife_src")

# Minimal static ncnn build: Vulkan + online SPIR-V only, zero OpenMP/RTTI/Exceptions
set(NCNN_SHARED_LIB OFF CACHE BOOL "" FORCE)
set(NCNN_INSTALL_SDK OFF CACHE BOOL "" FORCE)
set(NCNN_VULKAN ON CACHE BOOL "" FORCE)
set(NCNN_VULKAN_ONLINE_SPIRV ON CACHE BOOL "" FORCE)
set(NCNN_OPENMP OFF CACHE BOOL "" FORCE)
set(NCNN_THREADS ON CACHE BOOL "" FORCE)
set(NCNN_PIXEL ON CACHE BOOL "" FORCE)
set(NCNN_PIXEL_ROTATE OFF CACHE BOOL "" FORCE)
set(NCNN_PIXEL_AFFINE OFF CACHE BOOL "" FORCE)
set(NCNN_PIXEL_DRAWING OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_BENCHMARK OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(NCNN_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(NCNN_DISABLE_RTTI ON CACHE BOOL "" FORCE)
set(NCNN_DISABLE_EXCEPTION ON CACHE BOOL "" FORCE)
set(NCNN_INT8 OFF CACHE BOOL "" FORCE)
set(NCNN_SIMPLEVK OFF CACHE BOOL "" FORCE)

# Layers required by rife-v4.25-lite & rife-v4.25-heavy (+ ncnn internal Vulkan ops)
foreach(L
    concat convolution crop deconvolution eltwise flatten innerproduct input
    memorydata pooling prelu relu sigmoid slice split tile binaryop unaryop
    convolutiondepthwise padding expanddims interp clip packing cast
    pixelshuffle layernorm
)
    set(WITH_LAYER_${L} ON CACHE BOOL "" FORCE)
endforeach()

foreach(L
    absval argmax batchnorm bias bnll dropout elu embed exp log lrn mvn
    power proposal reduction reshape roipooling scale softmax spp tanh
    threshold rnn lstm squeeze normalize permute priorbox detectionoutput
    deconvolutiondepthwise shufflechannel instancenorm reorg
    yolodetectionoutput quantize dequantize yolov3detectionoutput
    psroipooling roialign requantize hardsigmoid selu hardswish noop
    deepcopy mish statisticspooling swish gemm groupnorm softplus gru
    multiheadattention gelu convolution1d pooling1d convolutiondepthwise1d
    convolution3d pooling3d matmul deconvolution1d
    deconvolutiondepthwise1d deconvolution3d deconvolutiondepthwise3d
    einsum deformableconv2d
)
    set(WITH_LAYER_${L} OFF CACHE BOOL "" FORCE)
endforeach()

add_subdirectory("${NCNN_SRC_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/ncnn_build" EXCLUDE_FROM_ALL)

macro(rife_add_shader SHADER_SRC)
    get_filename_component(SHADER_NAME_WE ${SHADER_SRC} NAME_WE)
    set(SHADER_HEADER "${CMAKE_CURRENT_BINARY_DIR}/${SHADER_NAME_WE}.comp.hex.h")
    add_custom_command(
        OUTPUT "${SHADER_HEADER}"
        COMMAND ${CMAKE_COMMAND}
            "-DSHADER_SRC=${RIFE_SRC_DIR}/${SHADER_SRC}"
            "-DSHADER_COMP_HEADER=${SHADER_HEADER}"
            -P "${RIFE_SRC_DIR}/generate_shader_comp_header.cmake"
        DEPENDS "${RIFE_SRC_DIR}/${SHADER_SRC}"
        COMMENT "Embedding RIFE shader ${SHADER_NAME_WE}.comp"
        VERBATIM
    )
    set_source_files_properties("${SHADER_HEADER}" PROPERTIES GENERATED TRUE)
    list(APPEND RIFE_SHADER_HEADERS "${SHADER_HEADER}")
endmacro()

rife_add_shader(rife_preproc.comp)
rife_add_shader(rife_postproc.comp)
rife_add_shader(rife_preproc_tta.comp)
rife_add_shader(rife_postproc_tta.comp)
rife_add_shader(rife_flow_tta_avg.comp)
rife_add_shader(rife_v2_flow_tta_avg.comp)
rife_add_shader(rife_v4_flow_tta_avg.comp)
rife_add_shader(rife_flow_tta_temporal_avg.comp)
rife_add_shader(rife_v2_flow_tta_temporal_avg.comp)
rife_add_shader(rife_v4_flow_tta_temporal_avg.comp)
rife_add_shader(rife_out_tta_temporal_avg.comp)
rife_add_shader(rife_v4_timestep.comp)
rife_add_shader(rife_v4_timestep_tta.comp)
rife_add_shader(warp.comp)
rife_add_shader(warp_pack4.comp)
rife_add_shader(warp_pack8.comp)
rife_add_shader(rife_pack_flow.comp)

add_library(rife_magma SHARED
    rife_c_api.cpp
    "${RIFE_SRC_DIR}/rife.cpp"
    "${RIFE_SRC_DIR}/warp.cpp"
    ${RIFE_SHADER_HEADERS}
)

target_include_directories(rife_magma PRIVATE
    "${CMAKE_CURRENT_BINARY_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${RIFE_SRC_DIR}"
)

target_compile_options(rife_magma PRIVATE
    -O3
    -ffunction-sections
    -fdata-sections
    -fno-exceptions
    -fno-rtti
)

target_link_libraries(rife_magma PRIVATE ncnn vulkan log android)
target_link_options(rife_magma PRIVATE
    -Wl,-z,max-page-size=16384
    -Wl,--gc-sections
    -Wl,--as-needed
    -Wl,--exclude-libs,ALL
)
