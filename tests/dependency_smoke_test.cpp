#include <placamera/frame_camera.h>
#include <plabundle/problem.h>
#include <placoordinate/types/CoordinateFrames.h>

int main()
{
    const auto projection = placamera::FrameProjectionModel::Perspective;
    const plabundle::Problem problem{};
    const placoordinate::RigidTransform transform = placoordinate::RigidTransform::identity();
    (void)projection;
    (void)problem;
    (void)transform;
    return 0;
}
