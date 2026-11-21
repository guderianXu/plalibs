#ifndef PLATEST_HPP
#define PLATEST_HPP

#include "platest.h"
#include <cstdio>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace platest {
namespace detail {
struct abort_test {};

inline std::string format(const char *value, int) { return value ? value : "(null)"; }
inline std::string format(char *value, int) { return value ? value : "(null)"; }
inline std::string format(char value, int) { return std::to_string(static_cast<unsigned char>(value)); }
inline std::string format(signed char value, int) { return std::to_string(static_cast<int>(value)); }
inline std::string format(unsigned char value, int) { return std::to_string(static_cast<unsigned int>(value)); }

/* operator<< is found through ADL; other enums fall back to their underlying value. */
template<class T>
auto format(const T &value, int) -> decltype(std::declval<std::ostream &>() << value, std::string()) {
    std::ostringstream out;
    out << value;
    return out.str();
}
template<class T>
typename std::enable_if<std::is_enum<T>::value, std::string>::type format(const T &value, long) {
    return format(static_cast<typename std::underlying_type<T>::type>(value), 0);
}
template<class T>
typename std::enable_if<!std::is_enum<T>::value, std::string>::type format(const T &, long) {
    return "<unprintable>";
}

class Message {
    std::ostringstream stream_;
public:
    template<class T> Message &operator<<(const T &value) { stream_ << value; return *this; }
    std::string str() const { return stream_.str(); }
};

template<class T> bool negative(T value, std::true_type) { return value < 0; }
template<class T> bool negative(T, std::false_type) { return false; }
struct Equal {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left == right); }
    bool from_order(int order) const { return order == 0; }
};
struct NotEqual {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left != right); }
    bool from_order(int order) const { return order != 0; }
};
struct Less {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left < right); }
    bool from_order(int order) const { return order < 0; }
};
struct LessEqual {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left <= right); }
    bool from_order(int order) const { return order <= 0; }
};
struct Greater {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left > right); }
    bool from_order(int order) const { return order > 0; }
};
struct GreaterEqual {
    template<class L, class R> bool operator()(const L &left, const R &right) const { return !!(left >= right); }
    bool from_order(int order) const { return order >= 0; }
};

template<class Op, class L, class R>
bool values_compare(const L &left, const R &right, std::true_type) {
    const bool ln = negative(left, std::is_signed<L>());
    const bool rn = negative(right, std::is_signed<R>());
    int order;
    if (ln != rn) order = ln ? -1 : 1;
    else if (ln) {
        const intmax_t l = static_cast<intmax_t>(left), r = static_cast<intmax_t>(right);
        order = (l > r) - (l < r);
    } else {
        const uintmax_t l = static_cast<uintmax_t>(left), r = static_cast<uintmax_t>(right);
        order = (l > r) - (l < r);
    }
    return Op().from_order(order);
}
template<class Op, class L, class R>
bool values_compare(const L &left, const R &right, std::false_type) { return Op()(left, right); }

template<class Op, class L, class R>
bool compare(const L &left, const R &right, const char *expr, const char *file, int line) {
    if (values_compare<Op>(left, right, std::integral_constant<bool,
            std::is_integral<L>::value && std::is_integral<R>::value>())) return true;
    const bool equality = std::is_same<Op, Equal>::value;
    const std::string message = std::string(expr) + (equality ? "\n  expected: " : "\n  left: ") + format(left, 0)
                              + (equality ? "\n    actual: " : "\n    right: ") + format(right, 0);
    pt_fail(file, line, message.c_str());
    return false;
}

inline void exception_failure(const char *file, int line, const char *phase, const char *what) noexcept {
    char message[2048];
    std::snprintf(message, sizeof(message),
        "Unhandled C++ exception during %s (reported at test definition): %s", phase, what);
    pt_fail(file, line, message);
}

template<class F> void invoke(F body, const char *file, int line, const char *phase) noexcept {
    const size_t depth = pt_context_depth();
    try { body(); }
    catch (const abort_test &) {}
    catch (const std::exception &error) { exception_failure(file, line, phase, error.what()); }
    catch (...) { exception_failure(file, line, phase, "unknown exception"); }
    pt_restore_context(depth);
}

struct IgnoreException {
    template<class E> void operator()(const E &) const {}
};

template<class Exception, class F, class Check>
bool check_throws(F body, Check check, const char *expr, const char *type, const char *file, int line) {
    const size_t depth = pt_context_depth();
    const size_t failures_before = pt_failure_count();
    try { body(); }
    catch (const abort_test &) { pt_restore_context(depth); throw; }
    catch (const Exception &error) {
        try { check(error); }
        catch (...) { pt_restore_context(depth); throw; }
        pt_restore_context(depth);
        return pt_failure_count() == failures_before;
    }
    catch (...) {
        try { throw; }
        catch (const std::exception &error) {
            const std::string message = std::string("Expected ") + type + " from " + expr
                + "; caught another std::exception: " + error.what();
            pt_fail(file, line, message.c_str());
        }
        catch (...) {
            const std::string message = std::string("Expected ") + type + " from " + expr
                + "; caught an exception of another type";
            pt_fail(file, line, message.c_str());
        }
        pt_restore_context(depth);
        return false;
    }
    const std::string message = std::string("Expected ") + type + " from " + expr + "; no exception was thrown";
    pt_fail(file, line, message.c_str());
    pt_restore_context(depth);
    return false;
}

template<class F>
bool check_no_throw(F body, const char *expr, const char *file, int line) {
    const size_t depth = pt_context_depth();
    try { body(); }
    catch (const abort_test &) { pt_restore_context(depth); throw; }
    catch (const std::exception &error) {
        const std::string message = std::string("Expected no exception from ") + expr + "; caught: " + error.what();
        pt_fail(file, line, message.c_str());
        pt_restore_context(depth);
        return false;
    }
    catch (...) {
        const std::string message = std::string("Expected no exception from ") + expr + "; caught an unknown exception";
        pt_fail(file, line, message.c_str());
        pt_restore_context(depth);
        return false;
    }
    pt_restore_context(depth);
    return true;
}
} // namespace detail

class ScopedTrace {
    size_t depth_;
public:
    ScopedTrace(const char *file, int line, const std::string &message)
        : depth_(pt_context_depth()) {
        pt_push_context(file, line, message.c_str());
    }
    ~ScopedTrace() noexcept {
        pt_restore_context(depth_);
    }
    ScopedTrace(const ScopedTrace &) = delete;
    ScopedTrace &operator=(const ScopedTrace &) = delete;
};

class Test {
public:
    virtual ~Test() {}
    virtual void SetUp() {}
    virtual void TearDown() {}
};

template<class T> class TestWithParam : public Test {
    const T *parameter_ = nullptr;
protected:
    void pt_bind_parameter(const T &parameter) { parameter_ = &parameter; }
public:
    using ParamType = T;
    const T &GetParam() const {
        if (!parameter_) throw std::logic_error("GetParam requires SetUp, test body, or TearDown");
        return *parameter_;
    }
};

namespace detail {
template<class F> void run_fixture(Test &instance, F body, const char *file, int line) {
    invoke([&] { instance.SetUp(); }, file, line, "SetUp");
    if (!pt_has_failure() && !pt_is_skipped()) invoke(body, file, line, "test body");
    invoke([&] { instance.TearDown(); }, file, line, "TearDown");
}
} // namespace detail
} // namespace platest

#define PT_DETAIL_ABORT() throw ::platest::detail::abort_test()
#define PT_TEST(s, n) \
    static void PT_DETAIL_NAME(s, n)(void); \
    static void pt_wrapper_##s##_##n(void) { \
        ::platest::detail::invoke(PT_DETAIL_NAME(s, n), __FILE__, __LINE__, "test body"); \
    } \
    static const pt_test_spec PT_DETAIL_DESC(s, n) = {#s, #n, pt_wrapper_##s##_##n, NULL, NULL}; \
    PT_DETAIL_AUTO(s, n) \
    static void PT_DETAIL_NAME(s, n)(void)

#define PT_TEST_F(fixture, n) \
    class pt_fixture_##fixture##_##n : public fixture { \
        void Body(); \
    public: \
        static void Run() { ::platest::detail::invoke([] { \
            pt_fixture_##fixture##_##n instance; \
            ::platest::detail::run_fixture(instance, [&] { instance.Body(); }, __FILE__, __LINE__); \
        }, __FILE__, __LINE__, "fixture construction"); } \
    }; \
    static const pt_test_spec PT_DETAIL_DESC(fixture, n) = {#fixture, #n, \
        &pt_fixture_##fixture##_##n::Run, NULL, NULL}; \
    PT_DETAIL_AUTO(fixture, n) \
    void pt_fixture_##fixture##_##n::Body()

/* Define the body before declaring its named instances, in the same source file. */
#define PT_TEST_P(fixture, n) \
    class pt_param_##fixture##_##n : public fixture { \
        void Body(); \
    public: \
        static void Run(const ParamType &parameter) { ::platest::detail::invoke([&] { \
            pt_param_##fixture##_##n instance; \
            instance.pt_bind_parameter(parameter); \
            ::platest::detail::run_fixture(instance, [&] { instance.Body(); }, __FILE__, __LINE__); \
        }, __FILE__, __LINE__, "fixture construction"); } \
    }; \
    void pt_param_##fixture##_##n::Body()

#define PT_INSTANTIATE_TEST(fixture, n, instance, ...) \
    static void pt_instance_##fixture##_##n##_##instance() { \
        ::platest::detail::invoke([] { \
            const pt_param_##fixture##_##n::ParamType parameter = __VA_ARGS__; \
            pt_param_##fixture##_##n::Run(parameter); \
        }, __FILE__, __LINE__, "parameter initialization"); \
    } \
    static const pt_test_spec pt_descriptor_##fixture##_##n##_##instance = \
        {#fixture, #n "_" #instance, pt_instance_##fixture##_##n##_##instance, NULL, NULL}; \
    PT_DETAIL_AUTO(fixture, n##_##instance)

#define PT_DETAIL_CPP_COMPARE(op, l, r, symbol) \
    ::platest::detail::compare<::platest::detail::op>((l), (r), #l " " symbol " " #r, __FILE__, __LINE__)
#define PT_EXPECT_EQ(l, r) ((void)PT_DETAIL_CPP_COMPARE(Equal, l, r, "=="))
#define PT_ASSERT_EQ(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(Equal, l, r, "==")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_NE(l, r) ((void)PT_DETAIL_CPP_COMPARE(NotEqual, l, r, "!="))
#define PT_ASSERT_NE(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(NotEqual, l, r, "!=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LT(l, r) ((void)PT_DETAIL_CPP_COMPARE(Less, l, r, "<"))
#define PT_ASSERT_LT(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(Less, l, r, "<")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_LE(l, r) ((void)PT_DETAIL_CPP_COMPARE(LessEqual, l, r, "<="))
#define PT_ASSERT_LE(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(LessEqual, l, r, "<=")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GT(l, r) ((void)PT_DETAIL_CPP_COMPARE(Greater, l, r, ">"))
#define PT_ASSERT_GT(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(Greater, l, r, ">")) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_GE(l, r) ((void)PT_DETAIL_CPP_COMPARE(GreaterEqual, l, r, ">="))
#define PT_ASSERT_GE(l, r) do { \
    if (!PT_DETAIL_CPP_COMPARE(GreaterEqual, l, r, ">=")) { PT_DETAIL_ABORT(); } \
} while (0)

#define PT_DETAIL_THROW_CHECK(statement, exception, check) \
    ::platest::detail::check_throws<exception>([&] { statement; }, (check), #statement, #exception, __FILE__, __LINE__)
#define PT_EXPECT_THROW_CHECK(statement, exception, check) ((void)PT_DETAIL_THROW_CHECK(statement, exception, check))
#define PT_ASSERT_THROW_CHECK(statement, exception, check) do { \
    if (!PT_DETAIL_THROW_CHECK(statement, exception, check)) { PT_DETAIL_ABORT(); } \
} while (0)
#define PT_EXPECT_THROW(statement, exception) \
    PT_EXPECT_THROW_CHECK(statement, exception, ::platest::detail::IgnoreException())
#define PT_ASSERT_THROW(statement, exception) \
    PT_ASSERT_THROW_CHECK(statement, exception, ::platest::detail::IgnoreException())
#define PT_EXPECT_NO_THROW(statement) \
    ((void)::platest::detail::check_no_throw([&] { statement; }, #statement, __FILE__, __LINE__))
#define PT_ASSERT_NO_THROW(statement) do { \
    if (!::platest::detail::check_no_throw([&] { statement; }, #statement, __FILE__, __LINE__)) { PT_DETAIL_ABORT(); } \
} while (0)

#define PT_DETAIL_JOIN_(a, b) a##b
#define PT_DETAIL_JOIN(a, b) PT_DETAIL_JOIN_(a, b)
#if defined(__COUNTER__)
#define PT_DETAIL_TRACE_ID __COUNTER__
#else
#define PT_DETAIL_TRACE_ID __LINE__
#endif
#define PT_SCOPED_TRACE(message) \
    const ::platest::ScopedTrace PT_DETAIL_JOIN(pt_trace_, PT_DETAIL_TRACE_ID)( \
        __FILE__, __LINE__, (::platest::detail::Message() << message).str())

#endif
