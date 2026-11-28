// Independent latest-start checker for two or three ordered programs.
#include <algorithm>
#include <cstdint>
#include <vector>

using I = std::int64_t;

extern "C" I latest_calendar(const I* a, int n, const I* b, int m, const I* c, int l,
                             const I* core, const I* head, int mode, int refund_ppm) {
    constexpr I horizon = I{1}<<59;
    const I* sequences[] = {a,b,c};
    const int lengths[] = {n,m,l};
    const int stride[] = {(m+1)*(l+1),l+1,1};
    std::vector<I> latest((n+1)*stride[0],-1);
    latest.back()=horizon;
    for (int i=n;i>=0;--i) for (int j=m;j>=0;--j) for (int k=l;k>=0;--k) {
        const int pos[]={i,j,k};
        const int index=i*stride[0]+j*stride[1]+k;
        if (i==n && j==m && k==l) continue;
        for (int mask=1;mask<(l?8:4);++mask) {
            const bool multi=(mask&(mask-1))!=0;
            if (!mode && multi) continue;
            if (((mask&1) && i==n) || ((mask&2) && j==m) || ((mask&4) && k==l)) continue;
            const int next=index+((mask&1)?stride[0]:0)+((mask&2)?stride[1]:0)+((mask&4)?1:0);
            if (latest[next]<0) continue;
            bool valid=true;
            I target=0, other=0, first=0, draft=0, outputs=0, saved=0, release=0, due=horizon, width=0;
            for(int s=0;s<3;++s) if(mask&(1<<s)) {
                if(pos[s]>=lengths[s]) { valid=false; break; }
                const I* op=sequences[s]+6*pos[s];
                if(op[0]==0) { if(multi) { valid=false; break; } first=op[3]; }
                if(op[0]==1) { target+=op[1]; if(s) other+=op[1]; else saved=op[3]*refund_ppm/1000000; }
                if(op[0]==2) draft=op[3];
                outputs+=op[2]; width+=op[1];
                due=std::min(due,op[5]); release=std::max(release,op[4]);
            }
            if(!valid || latest[next]<0 || outputs>64 || width>64 || (target && draft && mode<2)) continue;
            const I target_ns=std::max(core[other],core[target]-saved);
            const I price=first+head[outputs]+std::max(target_ns,draft);
            const I t=std::min(due,latest[next])-price;
            if(t>=release) latest[index]=std::max(latest[index],t);
        }
    }
    return latest[0];
}
