export function norm(s){
  return (s||'')
    .replace(/[\u064B-\u0652\u06D6-\u06ED\u0640]/g,'')   // harakat, waqf marks, tatweel
    .replace(/\u0670/g,'ا')                               // superscript alef -> alef
    .replace(/[أإآٱ]/g,'ا').replace(/ى/g,'ي').replace(/ة/g,'ه').replace(/ؤ/g,'و').replace(/ئ/g,'ي')
    .replace(/[^\u0621-\u064A ]/g,'').replace(/\s+/g,' ').trim();
}
export function lev(a,b){
  const A=[...a],B=[...b]; let prev=Array.from({length:B.length+1},(_,j)=>j);
  for(let i=1;i<=A.length;i++){ const cur=[i]; for(let j=1;j<=B.length;j++) cur[j]=Math.min(prev[j]+1,cur[j-1]+1,prev[j-1]+(A[i-1]!==B[j-1]?1:0)); prev=cur;}
  return prev[B.length];
}
export function sim(a,b){ if(!a.length&&!b.length) return 1; const m=Math.max(a.length,b.length); return 1-lev(a,b)/m; }

// word-level alignment ref vs hyp -> per ref word status
export function alignWords(refWords, hypWords, opts={}){
  const okT = opts.okT ?? 0.85, closeT = opts.closeT ?? 0.55;
  const n=refWords.length, m=hypWords.length;
  const S=[]; for(let i=0;i<n;i++){ S.push([]); for(let j=0;j<m;j++) S[i][j]=sim(refWords[i],hypWords[j]); }
  const D=Array.from({length:n+1},()=>new Array(m+1).fill(0));
  for(let i=1;i<=n;i++) D[i][0]=i;
  for(let j=1;j<=m;j++) D[0][j]=j;
  for(let i=1;i<=n;i++) for(let j=1;j<=m;j++){
    const sub = D[i-1][j-1] + (S[i-1][j-1]>=closeT ? (1-S[i-1][j-1]) : 1.2);
    D[i][j]=Math.min(sub, D[i-1][j]+1, D[i][j-1]+1);
  }
  let i=n,j=m; const out=new Array(n).fill(null); const extras=[];
  while(i>0||j>0){
    if(i>0&&j>0){
      const sub = D[i-1][j-1] + (S[i-1][j-1]>=closeT ? (1-S[i-1][j-1]) : 1.2);
      if(Math.abs(D[i][j]-sub)<1e-9){
        const s=S[i-1][j-1];
        out[i-1] = { status: s>=okT?'ok':(s>=closeT?'close':'wrong'), hyp: hypWords[j-1], sim:+s.toFixed(2) };
        i--;j--;continue;
      }
    }
    if(i>0 && Math.abs(D[i][j]-(D[i-1][j]+1))<1e-9){ out[i-1]={status:'missing',hyp:null,sim:0}; i--; continue; }
    if(j>0){ extras.push(hypWords[j-1]); j--; continue; }
    break;
  }
  return { words: out, extras, dist: D[n][m] };
}
