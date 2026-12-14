// Exact signed-threshold binary integer search. 16 mask bits, <=512 rows.
#include <algorithm>
#include <cstdint>
#include <vector>
#include <array>

using I = int64_t;
struct Search {
    int n;
    const I* a; // offset then contribution of each cut
    const int* err;
    std::array<I,512> score;
    I tail[17][512];
    int *best, *mask;
    int nodes=0, leaves=0, skipped=0;
    bool minimize;
    int answer=-1, cost=17;

    Search(int n_,const I* A,const int* E,int* B,int* M,bool mode)
        : n(n_), a(A), err(E), best(B), mask(M), minimize(mode) {
        for(int i=0;i<n;i++) {
            score[i]=a[17*i];
            tail[16][i]=0;
            for(int j=15;j>=0;j--)
                tail[j][i]=tail[j+1][i]+std::max<I>(0,a[17*i+j+1]);
        }
    }
    void visit(int j,int bits,int cuts){
        nodes++;
        if(minimize && (cuts>cost || (cuts==cost && bits>=answer))) {
            skipped++; return;
        }
        int maxC=0,minD=0;
        for(int i=0;i<n;i++){
            bool possible=score[i]+tail[j][i]>=0;
            if(minimize) {
                if(!possible){skipped++;return;}
            } else if(err[i]) maxC+=possible;
            else minD+=!possible;
        }
        if(!minimize && best[minD]>=maxC){skipped++;return;}
        if(j==16){
            leaves++;
            if(minimize){answer=bits;cost=cuts;}
            else for(int d=minD;d<=n && best[d]<maxC;d++){
                best[d]=maxC;
                mask[d]=bits;
            }
            return;
        }
        visit(j+1,bits,cuts);
        for(int i=0;i<n;i++) score[i]+=a[i*17+j+1];
        visit(j+1,bits|(1<<j),cuts+1);
        for(int i=0;i<n;i++) score[i]-=a[i*17+j+1];
    }
};
extern "C" int solve(int n,const I* a,const int* e,int* b,int* m,int* stats,int mode){
    if(n<1||n>512) return -2;
    Search solver(n,a,e,b,m,mode!=0);
    solver.visit(0,0,0);
    stats[0]=solver.nodes;
    stats[1]=solver.leaves;
    stats[2]=solver.skipped;
    return solver.answer;
}
