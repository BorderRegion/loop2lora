// Shortest path in the product of three word-boundary graphs, with an ordered prefill clock.
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

using Ns = std::int64_t;
struct Edge { Ns to, kind, due, incoming; };
struct Prefill { Ns release, cost, due; };
struct Incoming { int vertex, edge; };
using Back = std::array<Incoming,32>;

extern "C" int choose_blocks(const Prefill* pref,int np,const int* gates,
                             const int* a,const Edge* ea,int na,const int* b,const Edge* eb,int nb,
                             const int* c,const Edge* ec,int nc,const Ns* prices,int types,
                             int* steps,Ns* stats) {
    constexpr Ns infinity=Ns{1}<<60;
    const int sizes[]={na,nb,nc};
    const int* offset[]={a,b,c};
    const Edge* edges[]={ea,eb,ec};
    const int stride[]={nb*nc,nc,1};
    const auto volume=static_cast<std::size_t>(na)*nb*nc;
    std::array<std::vector<Back>,3> back;
    std::array<std::vector<Ns>,3> last_start;
    for (int r=0;r<3;++r) {
        back[r].resize(sizes[r]);
        last_start[r].assign(sizes[r],-1);
        last_start[r].back()=infinity;
        for (int v=0;v<sizes[r];++v) for (int e=offset[r][v];e<offset[r][v+1];++e) {
            const auto& edge=edges[r][e];
            if (edge.to<=v || edge.to>=sizes[r] || edge.incoming<1 || edge.incoming>31) return -2;
            back[r][edge.to][edge.incoming]={v,e};
        }
        // Even if every other job is free, each local transition still costs its solo duration.
        for (int v=sizes[r]-2;v>=0;--v) for (int e=offset[r][v];e<offset[r][v+1];++e) {
            const auto& edge=edges[r][e];
            const Ns solo=prices[edge.kind*types*types];
            last_start[r][v]=std::max(last_start[r][v],std::min(last_start[r][edge.to],edge.due)-solo);
        }
    }
    std::vector<Ns> pref_latest(np+1,infinity);
    for (int p=np-1;p>=0;--p) pref_latest[p]=std::min(pref_latest[p+1],pref[p].due)-pref[p].cost;
    std::vector<Ns> current(volume,infinity);
    // Only a small part of the product graph can be reached between any two first-token deadlines.
    constexpr std::size_t page_size=256;
    using Labels=std::array<std::uint16_t,page_size>;
    std::vector<std::unique_ptr<Labels>> parent(((np+1)*volume+page_size-1)/page_size);
    auto remember = [&](std::size_t state,std::uint16_t label) {
        auto& page=parent[state/page_size];
        if (!page) page=std::make_unique<Labels>();
        (*page)[state%page_size]=label;
    };
    current[0]=0;
    for (int p=0;p<=np;++p) {
        std::vector<std::pair<std::size_t,Ns>> after_prefill;
        const int limits[]={p>gates[0]?na:1,p>gates[1]?nb:1,p>gates[2]?nc:1};
        for (int i=0;i<limits[0];++i) for (int j=0;j<limits[1];++j) for (int k=0;k<limits[2];++k) {
            const int at[]={i,j,k};
            const auto state=static_cast<std::size_t>(i)*stride[0]+j*stride[1]+k;
            const Ns now=current[state];
            if (now==infinity || now>pref_latest[p] || now>last_start[0][i] ||
                now>last_start[1][j] || now>last_start[2][k]) continue;
            ++stats[0];
            if (p<np) {
                const Ns end=std::max(now,pref[p].release)+pref[p].cost;
                if (end<=pref[p].due) {
                    after_prefill.emplace_back(state,end);
                    remember((p+1)*volume+state,0x8000);
                }
            }
            int first[3],last[3];
            for (int r=0;r<3;++r) {
                first[r]=offset[r][at[r]];
                last[r]=p>gates[r]?offset[r][at[r]+1]:first[r];
            }
            for (int x=first[0]-1;x<last[0];++x) for (int y=first[1]-1;y<last[1];++y)
                for (int z=first[2]-1;z<last[2];++z) {
                    const int choices[]={x,y,z};
                    int type=0,advance=0;
                    std::uint16_t label=0;
                    Ns due=infinity;
                    for (int r=0;r<3;++r) {
                        type*=types;
                        if (choices[r]<first[r]) continue;
                        const auto& edge=edges[r][choices[r]];
                        type+=static_cast<int>(edge.kind);
                        advance+=(static_cast<int>(edge.to)-at[r])*stride[r];
                        due=std::min(due,edge.due);
                        label|=static_cast<std::uint16_t>(edge.incoming<<(5*r));
                    }
                    if (!advance || prices[type]<0) continue;
                    const Ns end=now+prices[type];
                    if (end<=due && end<current[state+advance]) {
                        current[state+advance]=end;
                        remember(p*volume+state+advance,label);
                    }
                }
        }
        if (p<np) {
            std::fill(current.begin(),current.end(),infinity);
            for (auto [state,end]:after_prefill) current[state]=end;
        }
    }
    stats[1]=current.back();
    if (current.back()==infinity) return -1;
    int v[]={na-1,nb-1,nc-1},p=np,n=0;
    while (p || v[0] || v[1] || v[2]) {
        const auto id=p*volume+static_cast<std::size_t>(v[0])*stride[0]+v[1]*stride[1]+v[2];
        if (!parent[id/page_size]) return -2;
        const auto move=(*parent[id/page_size])[id%page_size];
        int* dst=&steps[3*n++];
        dst[0]=dst[1]=dst[2]=0;
        if (move==0x8000) { dst[0]=-1; --p; continue; }
        if (!move) return -2;
        for (int r=0;r<3;++r) {
            const int slot=(move>>(5*r))&31;
            if (slot) {
                const auto prev=back[r][v[r]][slot];
                v[r]=prev.vertex;
                dst[r]=prev.edge+1;
            }
        }
    }
    // Return edges backwards: the wrapper replays the reversed sequence with a second integer clock.
    return n;
}
