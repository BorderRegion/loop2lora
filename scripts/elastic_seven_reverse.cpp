// Backward feasibility test: undo each last action and propagate latest starts.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Ns=std::int64_t;
struct Local { Ns release,due,prefill,kind; };
struct Edge { Ns target,kind,due,incoming; };
struct Previous { int shift,kind; Ns due; };

extern "C" int fit_guests(const Local* local,int count,const int* gate,const int* oa,const Edge* ea,int na,
        const int* ob,const Edge* eb,int nb,const int* oc,const Edge* ec,int nc,const int* kinds,
        const Ns* price,Ns end,int keep,int*,Ns* stats) {
    if (keep) return -2;
    const int size[]{na,nb,nc},stride[]{nb*nc,nc,1};
    const int* ranges[]{oa,ob,oc};
    const Edge* arcs[]{ea,eb,ec};
    const int kscale[]{kinds[1]*kinds[2],kinds[2],1};
    const int width=kinds[0]*kscale[0];
    std::vector<Ns> earliest(count+1,0);
    for (int m=0;m<count;++m) {
        const auto e=local[m];
        earliest[m+1]=e.prefill>=0 ? std::max(earliest[m],e.release)+e.prefill
                                  : earliest[m]+price[e.kind*width];
    }
    std::array<std::vector<std::vector<Previous>>,3> prev;
    std::array<std::vector<Ns>,3> first;
    for (int r=0;r<3;++r) {
        prev[r].resize(size[r]);
        first[r].assign(size[r],end+1);
        first[r][0]=earliest[gate[r]+1];
        for (int v=0;v<size[r];++v) {
            prev[r][v].push_back({0,0,end});
            for (int j=ranges[r][v];j<ranges[r][v+1];++j) {
                const auto e=arcs[r][j];
                const int k=static_cast<int>(e.kind)*kscale[r];
                prev[r][e.target].push_back({(static_cast<int>(e.target)-v)*stride[r],k,e.due});
                first[r][e.target]=std::min(first[r][e.target],first[r][v]+price[k]);
            }
        }
    }
    const std::size_t volume=static_cast<std::size_t>(na)*nb*nc;
    std::vector<Ns> here(volume,-1),before(volume,-1);
    here.back()=end;
    for (int m=count;m>=0;--m) {
        const bool pref=m && local[m-1].prefill>=0;
        const Ns* joint=m ? price+local[m-1].kind*width : price;
        const int lim[]{m>gate[0]?na:1,m>gate[1]?nb:1,m>gate[2]?nc:1};
        for (int i=lim[0]-1;i>=0;--i) for (int j=lim[1]-1;j>=0;--j) for (int k=lim[2]-1;k>=0;--k) {
            const auto id=static_cast<std::size_t>(i)*stride[0]+j*stride[1]+k;
            const Ns room=here[id];
            if (room<earliest[m] || (i && room<first[0][i]) || (j && room<first[1][j]) ||
                    (k && room<first[2][k])) continue;
            ++stats[0];
            if (pref && (!i || m-1>gate[0]) && (!j || m-1>gate[1]) && (!k || m-1>gate[2])) {
                const auto e=local[m-1];
                const Ns start=std::min(room,e.due)-e.prefill;
                if (start>=e.release) before[id]=std::max(before[id],start);
            }
            for (const auto a:prev[0][i]) for (const auto b:prev[1][j]) for (const auto c:prev[2][k]) {
                const int back=a.shift+b.shift+c.shift, kind=a.kind+b.kind+c.kind;
                const Ns due=std::min({room,a.due,b.due,c.due});
                if (back && price[kind]>=0)
                    here[id-back]=std::max(here[id-back],due-price[kind]);
                if (m && !pref && joint[kind]>=0)
                    before[id-back]=std::max(before[id-back],std::min(due,local[m-1].due)-joint[kind]);
            }
        }
        if (m) { here.swap(before); std::fill(before.begin(),before.end(),-1); }
    }
    stats[1]=here.front();
    return here.front()>=0 ? 0 : -1;
}
