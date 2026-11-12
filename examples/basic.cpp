#include <platest/platest.hpp>
#include <vector>
class Numbers : public platest::Test {
protected:
    std::vector<int> values;
    void SetUp() override { values.push_back(42); }
    void TearDown() override { values.clear(); }
};
PT_TEST_F(Numbers, append) {
    PT_ASSERT_EQ(std::size_t(1), values.size());
    PT_EXPECT_EQ(42, values.front());
}
