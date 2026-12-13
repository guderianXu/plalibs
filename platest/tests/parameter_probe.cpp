#include <platest/platest.hpp>
#include <cstdio>
#include <string>

enum class BackendKind { Cpu, Cuda, OpenCl };

class Backend : public platest::TestWithParam<BackendKind> {
    bool prepared_ = false;
protected:
    void SetUp() override {
        prepared_ = true;
        if (GetParam() == BackendKind::Cuda) PT_SKIP("CUDA device unavailable");
    }
    void TearDown() override {
        PT_EXPECT_TRUE(prepared_);
        if (GetParam() == BackendKind::Cuda) std::puts("CUDA teardown ran");
    }
};

PT_TEST_P(Backend, renders) {
    PT_ASSERT_TRUE(GetParam() != BackendKind::Cuda);
    const bool available = GetParam() == BackendKind::Cpu;
    PT_ASSERT_TRUE(available);
}
PT_INSTANTIATE_TEST(Backend, renders, cpu, BackendKind::Cpu)
PT_INSTANTIATE_TEST(Backend, renders, cuda, BackendKind::Cuda)
PT_INSTANTIATE_TEST(Backend, renders, opencl, BackendKind::OpenCl)
