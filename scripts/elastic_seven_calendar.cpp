// Interleave a priced local calendar with independent, root-confirmed guest block graphs.
#include <algorithm>
#include <array>
#include <cstdint>
#include <memory>
#include <vector>

using Ns = std::int64_t;
constexpr Ns never = Ns{1} << 57;
struct Local { Ns release, due, prefill, kind; };
struct Edge { Ns target, kind, due, incoming; };
struct Part { int delta, kind, label, reaches; Ns due; };
struct Previous { int vertex, edge; };

extern "C" int fit_guests(const Local* local, int count, const int* gates,
        const int* oa, const Edge* ea, int na, const int* ob, const Edge* eb, int nb,
        const int* oc, const Edge* ec, int nc, const int* kinds, const Ns* price, Ns end,
        int keep_route, int* route, Ns* stats) {
    const int size[]{na,nb,nc}, stride[]{nb*nc,nc,1};
    const int group_size=kinds[0]*kinds[1]*kinds[2];
    const int* offset[]{oa,ob,oc};
    const Edge* edges[]{ea,eb,ec};
    const std::size_t volume=static_cast<std::size_t>(na)*nb*nc;
    std::array<std::vector<std::vector<Part>>,3> move;
    std::array<std::vector<std::array<Previous,32>>,3> previous;
    std::array<std::vector<Ns>,3> latest;
    const int kind_stride[]{kinds[1]*kinds[2],kinds[2],1};
    for (int r=0;r<3;++r) {
        move[r].resize(size[r]);
        previous[r].resize(size[r]);
        latest[r].assign(size[r],-1);
        latest[r].back()=end;
        for (int v=size[r]-1;v>=0;--v) {
            auto& choices=move[r][v];
            choices.push_back({0,0,0,v,never});
            for (int j=offset[r][v];j<offset[r][v+1];++j) {
                const auto& e=edges[r][j];
                if (e.target<=v || e.target>=size[r] || e.incoming<1 || e.incoming>31) return -2;
                const int u=static_cast<int>(e.target);
                const int priced=static_cast<int>(e.kind)*kind_stride[r];
                choices.push_back({(u-v)*stride[r],priced,static_cast<int>(e.incoming)<<(5*r),u,e.due});
                previous[r][u][e.incoming]={v,j+1};
                latest[r][v]=std::max(latest[r][v],std::min(e.due,latest[r][u])-price[priced]);
            }
        }
    }
    std::vector<Ns> last(count+1,end);
    for (int m=count-1;m>=0;--m) {
        const auto& event=local[m];
        const Ns cost=event.prefill>=0 ? event.prefill : price[event.kind*group_size];
        last[m]=std::min(last[m+1],event.due)-cost;
    }
    std::vector<Ns> here(volume,never), next(volume,never);
    constexpr std::size_t page=512;
    using Page=std::array<std::uint16_t,page>;
    std::vector<std::unique_ptr<Page>> path(keep_route ? ((count+1)*volume+page-1)/page : 0);
    auto save=[&](int m,std::size_t id,int label) {
        if (!keep_route) return;
        id+=m*volume;
        auto& block=path[id/page];
        if (!block) block=std::make_unique<Page>();
        (*block)[id%page]=static_cast<std::uint16_t>(label);
    };
    here[0]=0;
    for (int m=0;m<=count;++m) {
        const bool advance=m<count;
        const bool prefill=advance && local[m].prefill>=0;
        const int limits[]{m>gates[0]?na:1,m>gates[1]?nb:1,m>gates[2]?nc:1};
        const Ns* combined=advance ? price+local[m].kind*group_size : price;
        for (int i=0;i<limits[0];++i) for (int j=0;j<limits[1];++j) for (int k=0;k<limits[2];++k) {
            const auto id=static_cast<std::size_t>(i)*stride[0]+j*stride[1]+k;
            const Ns t=here[id];
            if (t>last[m] || t>latest[0][i] || t>latest[1][j] || t>latest[2][k]) continue;
            ++stats[0];
            if (prefill) {
                const Ns stop=std::max(t,local[m].release)+local[m].prefill;
                if (stop<=local[m].due && stop<=last[m+1] && stop<next[id]) {
                    next[id]=stop;
                    save(m+1,id,0x8000);
                }
            }
            for (const auto& a:move[0][i]) {
                if (a.delta && m<=gates[0]) break;
                for (const auto& b:move[1][j]) {
                    if (b.delta && m<=gates[1]) break;
                    for (const auto& c:move[2][k]) {
                        if (c.delta && m<=gates[2]) break;
                        const auto dest=id+a.delta+b.delta+c.delta;
                        const int type=a.kind+b.kind+c.kind;
                        const int mark=a.label|b.label|c.label;
                        const Ns until=std::min({a.due,b.due,c.due,latest[0][a.reaches],
                                                 latest[1][b.reaches],latest[2][c.reaches]});
                        if (dest!=id && price[type]>=0) {
                            const Ns stop=t+price[type];
                            if (stop<=until && stop<=last[m] && stop<here[dest]) {
                                here[dest]=stop;
                                save(m,dest,mark);
                            }
                        }
                        if (advance && !prefill && combined[type]>=0) {
                            const Ns stop=t+combined[type];
                            if (stop<=until && stop<=local[m].due && stop<=last[m+1] && stop<next[dest]) {
                                next[dest]=stop;
                                save(m+1,dest,0x8000|mark);
                            }
                        }
                    }
                }
            }
        }
        if (advance) {
            here.swap(next);
            std::fill(next.begin(),next.end(),never);
        }
    }
    stats[1]=here.back();
    if (here.back()==never) return -1;
    if (!keep_route) return 0;
    int v[]{na-1,nb-1,nc-1},m=count,n=0;
    while (m||v[0]||v[1]||v[2]) {
        const auto id=m*volume+static_cast<std::size_t>(v[0])*stride[0]+v[1]*stride[1]+v[2];
        if (!path[id/page]) return -2;
        const auto label=(*path[id/page])[id%page];
        if (!label) return -2;
        int* row=route+4*n++;
        row[0]=(label&0x8000) ? 1 : 0;
        m-=row[0];
        for (int r=0;r<3;++r) {
            const int slot=(label>>(5*r))&31;
            row[r+1]=0;
            if (slot) {
                const auto back=previous[r][v[r]][slot];
                row[r+1]=back.edge;
                v[r]=back.vertex;
            }
        }
    }
    return n;
}
