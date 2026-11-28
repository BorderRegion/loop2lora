// Independent latest-start recurrence. Undo the final paid transition on any nonempty group of streams.
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

using Clock=std::int64_t;
struct Pref { Clock release,price,due; };
struct Arc { Clock end,kind,due,slot; };
struct Back { int source,kind; Clock due; };

extern "C" Clock latest_deadline_start(const Pref* pref,int count,const int* gates,const int* aa,const Arc* ea,int na,
                                       const int* ab,const Arc* eb,int nb,const int* ac,const Arc* ec,int nc,
                                       const Clock* table,int kinds,Clock final_limit) {
    const int size[]={na,nb,nc},stride[]={nb*nc,nc,1};
    const int* ranges[]={aa,ab,ac};
    const Arc* edge[]={ea,eb,ec};
    const std::size_t nodes=static_cast<std::size_t>(na)*nb*nc;
    std::vector<Clock> pref_begin(count+1,0);
    for(int s=0;s<count;++s)
        pref_begin[s+1]=std::max(pref_begin[s],pref[s].release)+pref[s].price;
    std::array<std::vector<std::vector<Back>>,3> prev;
    std::array<std::vector<Clock>,3> first;
    for(int r=0;r<3;++r) {
        prev[r].resize(size[r]);
        first[r].assign(size[r],Clock{1}<<59);
        first[r][0]=gates[r]<count?pref_begin[gates[r]+1]:0;
        for(int at=0;at<size[r];++at) for(int j=ranges[r][at];j<ranges[r][at+1];++j) {
            const auto e=edge[r][j];
            prev[r][e.end].push_back({at,static_cast<int>(e.kind),e.due});
            first[r][e.end]=std::min(first[r][e.end],first[r][at]+table[e.kind]);
        }
    }
    std::vector<Clock> latest(nodes,-1);
    latest.back()=final_limit;
    for(int s=count;s>=0;--s) {
        std::vector<std::pair<std::size_t,Clock>> undone;
        const int max_at[]={s>gates[0]?na:1,s>gates[1]?nb:1,s>gates[2]?nc:1};
        for(int i=max_at[0]-1;i>=0;--i) for(int j=max_at[1]-1;j>=0;--j) for(int k=max_at[2]-1;k>=0;--k) {
            const int v[]={i,j,k};
            const auto id=static_cast<std::size_t>(i)*stride[0]+j*stride[1]+k;
            const Clock t=latest[id];
            if(t<pref_begin[s]) continue;
            if((i && t<first[0][i]) || (j && t<first[1][j]) || (k && t<first[2][k])) continue;
            if(s) {
                bool can=true;
                for(int r=0;r<3;++r) if(gates[r]==s-1 && v[r]) can=false;
                const Clock begin=std::min(t,pref[s-1].due)-pref[s-1].price;
                if(can && begin>=pref[s-1].release) undone.emplace_back(id,begin);
            }
            for(int x=-1;x<static_cast<int>(prev[0][i].size());++x)
                for(int y=-1;y<static_cast<int>(prev[1][j].size());++y)
                    for(int z=-1;z<static_cast<int>(prev[2][k].size());++z) {
                        if(x<0 && y<0 && z<0) continue;
                        int choice[]={x,y,z},type=0,delta=0;
                        Clock deadline=t;
                        for(int r=0;r<3;++r) {
                            type*=kinds;
                            if(choice[r]<0) continue;
                            const auto& back=prev[r][v[r]][choice[r]];
                            type+=back.kind;
                            delta+=(v[r]-back.source)*stride[r];
                            deadline=std::min(deadline,back.due);
                        }
                        if(table[type]>=0) latest[id-delta]=std::max(latest[id-delta],deadline-table[type]);
                    }
        }
        if(s) {
            std::fill(latest.begin(),latest.end(),-1);
            for(auto [id,t]:undone) latest[id]=t;
        }
    }
    return latest[0];
}
