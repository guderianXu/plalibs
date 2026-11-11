#include <bit>

#include "output.h"

namespace placv
{
    namespace
    {
        enum class BitOperation
        {
            And,
            Or,
            Xor,
            Not
        };

        void applyBits(ConstImageView left, ConstImageView right, ImageView destination, BitOperation operation)
        {
            detail::matching(left, right);
            detail::validateDestination(destination, left.info());
            detail::disjoint(left, destination);
            detail::disjoint(right, destination);
            if (left.pixelType() == PixelType::Float32 || left.pixelType() == PixelType::Float64)
            {
                throw ArgumentError("Bitwise operations require integral pixel types");
            }
            detail::dispatch(left.pixelType(),
                             [&]<typename T>() -> void
                             {
                                 if constexpr (std::is_integral_v<T>)
                                 {
                                     using U = std::make_unsigned_t<T>;
                                     for (std::size_t y = 0; y < left.height(); ++y)
                                     {
                                         const std::span<const T> a = left.row<T>(y);
                                         const std::span<const T> b = right.row<T>(y);
                                         std::span<T> output = destination.row<T>(y);
                                         for (std::size_t i = 0; i < a.size(); ++i)
                                         {
                                             const U ua = std::bit_cast<U>(a[i]);
                                             const U ub = std::bit_cast<U>(b[i]);
                                             U value = 0;
                                             switch (operation)
                                             {
                                             case BitOperation::And:
                                                 value = static_cast<U>(ua & ub);
                                                 break;
                                             case BitOperation::Or:
                                                 value = static_cast<U>(ua | ub);
                                                 break;
                                             case BitOperation::Xor:
                                                 value = static_cast<U>(ua ^ ub);
                                                 break;
                                             case BitOperation::Not:
                                                 value = static_cast<U>(~ua);
                                                 break;
                                             }
                                             output[i] = std::bit_cast<T>(value);
                                         }
                                     }
                                 }
                             });
        }
    } // namespace

    void bitwiseAnd(ConstImageView left, ConstImageView right, ImageView destination)
    {
        applyBits(left, right, destination, BitOperation::And);
    }
    void bitwiseOr(ConstImageView left, ConstImageView right, ImageView destination)
    {
        applyBits(left, right, destination, BitOperation::Or);
    }
    void bitwiseXor(ConstImageView left, ConstImageView right, ImageView destination)
    {
        applyBits(left, right, destination, BitOperation::Xor);
    }
    void bitwiseNot(ConstImageView source, ImageView destination)
    {
        applyBits(source, source, destination, BitOperation::Not);
    }

    void bitwiseAnd(ConstImageView left, ConstImageView right, Image& destination)
    {
        detail::writeImage(destination,
                           left.info(),
                           {left, right},
                           [&](ImageView output) -> void { bitwiseAnd(left, right, output); });
    }
    void bitwiseOr(ConstImageView left, ConstImageView right, Image& destination)
    {
        detail::writeImage(
            destination, left.info(), {left, right}, [&](ImageView output) -> void { bitwiseOr(left, right, output); });
    }
    void bitwiseXor(ConstImageView left, ConstImageView right, Image& destination)
    {
        detail::writeImage(destination,
                           left.info(),
                           {left, right},
                           [&](ImageView output) -> void { bitwiseXor(left, right, output); });
    }
    void bitwiseNot(ConstImageView source, Image& destination)
    {
        detail::writeImage(
            destination, source.info(), {source}, [&](ImageView output) -> void { bitwiseNot(source, output); });
    }
    Image bitwiseAnd(ConstImageView left, ConstImageView right)
    {
        Image output;
        bitwiseAnd(left, right, output);
        return output;
    }
    Image bitwiseOr(ConstImageView left, ConstImageView right)
    {
        Image output;
        bitwiseOr(left, right, output);
        return output;
    }
    Image bitwiseXor(ConstImageView left, ConstImageView right)
    {
        Image output;
        bitwiseXor(left, right, output);
        return output;
    }
    Image bitwiseNot(ConstImageView source)
    {
        Image output;
        bitwiseNot(source, output);
        return output;
    }
} // namespace placv
