#include <plasfm/plasfm.hpp>

int main()
{
    const plasfm::Result result = plasfm::run(plasfm::Problem{});
    return result.status == plasfm::Status::InvalidInput ? 0 : 1;
}
