#include <plasfm/sfm.hpp>

#include <cassert>

int main()
{
    const plasfm::Result result = plasfm::run(plasfm::Problem{});
    assert(result.status == plasfm::Status::InvalidInput);
    assert(!result.diagnostics.empty());
    return 0;
}
