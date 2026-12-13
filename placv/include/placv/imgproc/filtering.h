#pragma once

#include <cstddef>

#include "placv/core/image.h"
#include "placv/core/detail/image_input.h"
#include "placv/imgproc/types.h"
#include "placv/imgproc/histogram.h"

namespace placv
{
    // CPU synchronous, preserving source type/bands. Positive odd square kernels;
    // Reflect101/Replicate borders relative to the supplied ROI. No in-place writes.
    Image meanBlur(ConstImageView source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Reflect101);
    void meanBlur(ConstImageView source,
                  ImageView destination,
                  std::size_t kernel_size = 3,
                  BorderMode border = BorderMode::Reflect101);
    void meanBlur(ConstImageView source,
                  Image& destination,
                  std::size_t kernel_size = 3,
                  BorderMode border = BorderMode::Reflect101);
    Image medianBlur(ConstImageView source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Replicate);
    void medianBlur(ConstImageView source,
                    ImageView destination,
                    std::size_t kernel_size = 3,
                    BorderMode border = BorderMode::Replicate);
    void medianBlur(ConstImageView source,
                    Image& destination,
                    std::size_t kernel_size = 3,
                    BorderMode border = BorderMode::Replicate);

    enum class MorphShape
    {
        Rectangle,
        Cross,
        Ellipse
    };
    enum class MorphOperation
    {
        Erode,
        Dilate,
        Open,
        Close,
        Gradient,
        TopHat,
        BlackHat
    };
    Image erode(ConstImageView source,
                std::size_t kernel_size = 3,
                MorphShape shape = MorphShape::Rectangle,
                std::size_t iterations = 1,
                BorderMode border = BorderMode::Reflect101);
    void erode(ConstImageView source,
               ImageView destination,
               std::size_t kernel_size = 3,
               MorphShape shape = MorphShape::Rectangle,
               std::size_t iterations = 1,
               BorderMode border = BorderMode::Reflect101);
    void erode(ConstImageView source,
               Image& destination,
               std::size_t kernel_size = 3,
               MorphShape shape = MorphShape::Rectangle,
               std::size_t iterations = 1,
               BorderMode border = BorderMode::Reflect101);
    Image dilate(ConstImageView source,
                 std::size_t kernel_size = 3,
                 MorphShape shape = MorphShape::Rectangle,
                 std::size_t iterations = 1,
                 BorderMode border = BorderMode::Reflect101);
    void dilate(ConstImageView source,
                ImageView destination,
                std::size_t kernel_size = 3,
                MorphShape shape = MorphShape::Rectangle,
                std::size_t iterations = 1,
                BorderMode border = BorderMode::Reflect101);
    void dilate(ConstImageView source,
                Image& destination,
                std::size_t kernel_size = 3,
                MorphShape shape = MorphShape::Rectangle,
                std::size_t iterations = 1,
                BorderMode border = BorderMode::Reflect101);
    Image morphology(ConstImageView source,
                     MorphOperation operation,
                     std::size_t kernel_size = 3,
                     MorphShape shape = MorphShape::Rectangle,
                     std::size_t iterations = 1,
                     BorderMode border = BorderMode::Reflect101);
    void morphology(ConstImageView source,
                    ImageView destination,
                    MorphOperation operation,
                    std::size_t kernel_size = 3,
                    MorphShape shape = MorphShape::Rectangle,
                    std::size_t iterations = 1,
                    BorderMode border = BorderMode::Reflect101);
    void morphology(ConstImageView source,
                    Image& destination,
                    MorphOperation operation,
                    std::size_t kernel_size = 3,
                    MorphShape shape = MorphShape::Rectangle,
                    std::size_t iterations = 1,
                    BorderMode border = BorderMode::Reflect101);

    // Integral images only; operations preserve bit patterns of signed samples.
    Image bitwiseAnd(ConstImageView left, ConstImageView right);
    void bitwiseAnd(ConstImageView left, ConstImageView right, ImageView destination);
    void bitwiseAnd(ConstImageView left, ConstImageView right, Image& destination);
    Image bitwiseOr(ConstImageView left, ConstImageView right);
    void bitwiseOr(ConstImageView left, ConstImageView right, ImageView destination);
    void bitwiseOr(ConstImageView left, ConstImageView right, Image& destination);
    Image bitwiseXor(ConstImageView left, ConstImageView right);
    void bitwiseXor(ConstImageView left, ConstImageView right, ImageView destination);
    void bitwiseXor(ConstImageView left, ConstImageView right, Image& destination);
    Image bitwiseNot(ConstImageView source);
    void bitwiseNot(ConstImageView source, ImageView destination);
    void bitwiseNot(ConstImageView source, Image& destination);

    enum class AdaptiveMethod
    {
        Mean,
        Gaussian
    };
    Image adaptiveThreshold(ConstImageView source,
                            std::size_t block_size = 11,
                            double offset = 2,
                            AdaptiveMethod method = AdaptiveMethod::Gaussian,
                            double maximum = 255,
                            ThresholdMode mode = ThresholdMode::Binary);
    void adaptiveThreshold(ConstImageView source,
                           ImageView destination,
                           std::size_t block_size = 11,
                           double offset = 2,
                           AdaptiveMethod method = AdaptiveMethod::Gaussian,
                           double maximum = 255,
                           ThresholdMode mode = ThresholdMode::Binary);
    void adaptiveThreshold(ConstImageView source,
                           Image& destination,
                           std::size_t block_size = 11,
                           double offset = 2,
                           AdaptiveMethod method = AdaptiveMethod::Gaussian,
                           double maximum = 255,
                           ThresholdMode mode = ThresholdMode::Binary);
    Image equalizeHist(ConstImageView source);
    void equalizeHist(ConstImageView source, ImageView destination);
    void equalizeHist(ConstImageView source, Image& destination);
    // clip_limit=0 disables clipping. Tiles extend at right/bottom using Reflect101.
    Image clahe(ConstImageView source, double clip_limit = 2, std::size_t tiles_x = 8, std::size_t tiles_y = 8);
    void clahe(ConstImageView source,
               ImageView destination,
               double clip_limit = 2,
               std::size_t tiles_x = 8,
               std::size_t tiles_y = 8);
    void clahe(ConstImageView source,
               Image& destination,
               double clip_limit = 2,
               std::size_t tiles_x = 8,
               std::size_t tiles_y = 8);
    // Named rvalue-reference parameters borrow only during this synchronous call.
    // No pixel copies/moves are introduced and Image -> stored view conversion stays forbidden.
    inline Image meanBlur(const Image&& source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Reflect101)
    {
        return meanBlur(source.view(), kernel_size, border);
    }
    inline Image
    medianBlur(const Image&& source, std::size_t kernel_size = 3, BorderMode border = BorderMode::Replicate)
    {
        return medianBlur(source.view(), kernel_size, border);
    }
    inline Image erode(const Image&& source,
                       std::size_t kernel_size = 3,
                       MorphShape shape = MorphShape::Rectangle,
                       std::size_t iterations = 1,
                       BorderMode border = BorderMode::Reflect101)
    {
        return erode(source.view(), kernel_size, shape, iterations, border);
    }
    inline Image dilate(const Image&& source,
                        std::size_t kernel_size = 3,
                        MorphShape shape = MorphShape::Rectangle,
                        std::size_t iterations = 1,
                        BorderMode border = BorderMode::Reflect101)
    {
        return dilate(source.view(), kernel_size, shape, iterations, border);
    }
    inline Image morphology(const Image&& source,
                            MorphOperation operation,
                            std::size_t kernel_size = 3,
                            MorphShape shape = MorphShape::Rectangle,
                            std::size_t iterations = 1,
                            BorderMode border = BorderMode::Reflect101)
    {
        return morphology(source.view(), operation, kernel_size, shape, iterations, border);
    }
    inline Image bitwiseNot(const Image&& source)
    {
        return bitwiseNot(source.view());
    }
    inline Image adaptiveThreshold(const Image&& source,
                                   std::size_t block_size = 11,
                                   double offset = 2,
                                   AdaptiveMethod method = AdaptiveMethod::Gaussian,
                                   double maximum = 255,
                                   ThresholdMode mode = ThresholdMode::Binary)
    {
        return adaptiveThreshold(source.view(), block_size, offset, method, maximum, mode);
    }
    inline Image equalizeHist(const Image&& source)
    {
        return equalizeHist(source.view());
    }
    inline Image clahe(const Image&& source, double clip_limit = 2, std::size_t tiles_x = 8, std::size_t tiles_y = 8)
    {
        return clahe(source.view(), clip_limit, tiles_x, tiles_y);
    }

    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image bitwiseAnd(L&& left, R&& right)
    {
        return bitwiseAnd(detail::inputView(left), detail::inputView(right));
    }
    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image bitwiseOr(L&& left, R&& right)
    {
        return bitwiseOr(detail::inputView(left), detail::inputView(right));
    }
    template <detail::ImageInput L, detail::ImageInput R>
        requires(detail::TemporaryImageInput<L> || detail::TemporaryImageInput<R>)
    Image bitwiseXor(L&& left, R&& right)
    {
        return bitwiseXor(detail::inputView(left), detail::inputView(right));
    }
} // namespace placv
