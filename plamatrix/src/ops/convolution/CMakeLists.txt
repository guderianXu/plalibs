target_sources(plamatrix PRIVATE
    convolution.cpp
    image_filters.cpp
    image_descriptors.cpp
    hct_pyramid.cpp
    dispatch.cpp
    cpu/convolution.cpp
    cpu/direct.cpp)

if(PLAMATRIX_WITH_CUDA)
    # Match separate multiply/add Tensor operations in the ordered filter and gradient votes.
    set_source_files_properties(cuda/image_filters.cu cuda/image_descriptors.cu TARGET_DIRECTORY plamatrix PROPERTIES COMPILE_OPTIONS "--fmad=false")
    target_sources(plamatrix PRIVATE cuda/convolution.cu cuda/direct.cu cuda/image_filters.cu cuda/image_descriptors.cu)
endif()

if(PLAMATRIX_WITH_OPENCL)
    target_sources(plamatrix PRIVATE opencl/convolution.cpp)
endif()

if(PLAMATRIX_WITH_VULKAN)
    target_sources(plamatrix PRIVATE vulkan/convolution.cpp)
    plamatrix_add_operator_vulkan_shader(ops_conv2d vulkan/conv2d.comp)
endif()
