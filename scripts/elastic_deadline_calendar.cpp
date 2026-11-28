// Earliest finish for three fixed programs and an ordered sequence of exclusive prefills.
// Event types index a tariff for the entire simultaneous operation, including all heads.
#include <algorithm>
#include <cstdint>
#include <vector>

using Ns = std::int64_t;
struct Step { Ns type, deadline; };
struct Prefill { Ns release, duration, deadline; };

extern "C" int earliest_calendar(const Prefill* pref, int np, const int* gates,
                                 const Step* a, int na, const Step* b, int nb, const Step* c, int nc,
                                 const Ns* tariff, int types, std::uint8_t* result) {
    constexpr Ns infinity = Ns{1} << 60;
    const Step* sequences[] = {a,b,c};
    const int lengths[] = {na,nb,nc};
    const int stride[] = {(nb+1)*(nc+1),nc+1,1};
    const std::size_t volume = static_cast<std::size_t>(na+1)*stride[0];
    std::vector<Ns> earliest(volume*(np+1),infinity);
    std::vector<std::uint8_t> previous(earliest.size());
    earliest[0] = 0;
    for (int p=0;p<=np;++p) for (int i=0;i<=na;++i) for (int j=0;j<=nb;++j) for (int k=0;k<=nc;++k) {
        const int cursor[] = {i,j,k};
        const auto here = p*volume+i*stride[0]+j*stride[1]+k;
        const Ns start = earliest[here];
        if (start == infinity) continue;
        auto improve = [&](std::size_t advance, Ns end, Ns due, int move) {
            if (end <= due && end < earliest[here+advance]) {
                earliest[here+advance] = end;
                previous[here+advance] = static_cast<std::uint8_t>(move);
            }
        };
        if (p < np) improve(volume,std::max(start,pref[p].release)+pref[p].duration,pref[p].deadline,8);
        int ready = 0;
        for (int r=0;r<3;++r) if (p>gates[r] && cursor[r]<lengths[r]) ready |= 1<<r;
        for (int move=ready;move;move=(move-1)&ready) {
            int type[3] = {}, advance=0;
            Ns deadline=infinity;
            for (int r=0;r<3;++r) if (move&(1<<r)) {
                const auto step=sequences[r][cursor[r]];
                type[r]=static_cast<int>(step.type);
                deadline=std::min(deadline,step.deadline);
                advance+=stride[r];
            }
            const Ns price=tariff[(type[0]*types+type[1])*types+type[2]];
            if (price>=0) improve(advance,start+price,deadline,move);
        }
    }
    if (earliest.back()==infinity) return -1;
    int length=0;
    for (std::size_t state=earliest.size()-1;state;) {
        const auto move=previous[state];
        result[length++]=move;
        if (move==8) state-=volume;
        else for (int r=0;r<3;++r) if (move&(1<<r)) state-=stride[r];
    }
    std::reverse(result,result+length);
    return length;
}
