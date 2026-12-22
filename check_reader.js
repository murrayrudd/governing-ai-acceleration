const fs=require('fs'),vm=require('vm'),assert=require('assert');
const path=require('path');
const folder=path.resolve(process.argv[2]||'output');
const code=fs.readFileSync(path.join(folder,'explore.html'),'utf8');
let nodes={}; for(let m of code.matchAll(/ id="([a-z]+)"/g)){assert(!nodes[m[1]]);nodes[m[1]]={}}
for(let m of code.matchAll(/<select id="([a-z]+)">(.+?)<\/select>/g)){
 let opt=Array.from(m[2].matchAll(/<option value="(.*?)"( selected)?>/g));nodes[m[1]].value=(opt.find(x=>x[2])||opt[0])[1];
}
const ctx=vm.createContext({document:{getElementById:id=>nodes[id]}});
let run=s=>vm.runInContext(s,ctx);
run(code.split('<script>')[1].split('</script>')[0]);assert(nodes.intro.textContent.startsWith('C+ '));
const expected={'low':'I60','high':'Z+','reference':'C+','actor':'C+','hard':'Z+'};
for(let [b,k] of Object.entries(expected)){nodes[b].onclick();assert(nodes.intro.textContent.startsWith(k+' '))}
const raw=fs.readFileSync(path.join(folder,'results','aspirations.csv'),'utf8').trim().split('\n'),header=raw.shift().split(',');let cnt=0;
for(let s of raw){let r=s.split(','); if(r[0]!='validation')continue;
const i=Number(r[2]),arg=[i>>5,(i>>3)%4,(i>>2)%2,(i>>1)%2,i%2,r[1]];
let z=run('model(...'+JSON.stringify(arg)+')');
assert(z.k===i&&z.rows.length===32&&Math.abs(z.all-Number(r[4]))<1e-8&&Math.abs(z.work-Number(r[6]))<1e-8);
for(let [n,v,m,d] of z.rows){assert(Math.abs(Number(r[header.indexOf(n)])-v)<1e-8&&m>=0&&m<=100&&d>=0)}
assert(z.winners.map(x=>x[0]).includes(r[3]));
cnt++}
assert(cnt===256)
console.log('Checked all 256 combinations, 8192 entries, five presets.')
for(const k of [0,1]){
 nodes.casepick.value=k;nodes.casepick.onchange();let days=[];
 for(let i=0;i<=Number(nodes.day.max);i++){nodes.day.value=String(i);nodes.day.oninput();if(nodes.datesummary.textContent.includes('Both filters are satisfied.'))days.push(i)}
 assert(days.length===(k?39:42));assert(days[0]===(k?199:75));assert(days[2]===(k?205:77))
}
nodes.signed.value='1';nodes.cost.value='20';nodes.cost.oninput();assert(nodes.costsummary.textContent.includes('+9.51'));
nodes.cost.value='50';nodes.cost.oninput();assert(nodes.costsummary.textContent.includes('−6.82'));
console.log('Checked all 359 case dates and the two reported authority reversals.')

const carry=run('data.carry');
let nCarry=0;
for (const line of fs.readFileSync(path.join(folder,'results','response.csv'),'utf8').trim().split('\n').slice(1)) {
 const [sample,family,rule,exponent,chi,alpha,slack,block,n,joint]=line.split(',');
 if(sample!=='validation'||family!=='rising'||+exponent!==1||+alpha!==0.25||+block!==0||+slack!==0)continue;
 const a=Math.round(+chi*20),b=['B1','B2','F1','F2','S1','S2'].indexOf(rule);
 assert(+n===4059 && Math.abs(carry[a][b]-Number(joint))<1e-8);nCarry++;
}
assert(nCarry===126);
for(const [level,b,f] of [[0,'+2.34','+2.17'],[20,'−6.82','−5.90']]){
 nodes.carry.value=String(level);nodes.carry.oninput();assert(nodes.votegap.textContent.includes(b)&&nodes.filegap.textContent.includes(f));
}
console.log('Checked 126 delivery comparisons and both board procedures at both endpoints.');
