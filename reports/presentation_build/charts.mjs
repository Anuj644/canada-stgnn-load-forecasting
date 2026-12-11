import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const modules='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(modules,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const data=JSON.parse(await fs.readFile('reports/presentation_build/evidence.json','utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
const blue='#2F6FD0',teal='#0D7F86',gray='#BDCADA',navy='#1B2A49';
const metric=(dataset,period,model)=>Number(data.metrics.find(r=>r.dataset===dataset&&r.period===period&&r.model===model&&r.level==='D').mae_mean);
const baseline=(dataset,period,model)=>Number(data.baselines.find(r=>r.dataset===dataset&&r.period===period&&r.model===model).baseline_mae);
function frame(slideNo,shapeId){const g=data.structure[slideNo-1].shapes.find(s=>s.id===String(shapeId)).geometry;return {left:Number(g[0].x)/9525,top:Number(g[0].y)/9525,width:Number(g[1].cx)/9525,height:Number(g[1].cy)/9525};}
const axis={textStyle:{typeface:'Nunito',fontSize:'8.5pt',fill:navy},line:{style:'solid',fill:'#CBD5E1',width:.5}};
const axisTitle=text=>({text,textStyle:{typeface:'Nunito',fontSize:'9pt',fill:navy}});
const donorMap=[];
function bar(slideNo,shapeId,title,categories,series,options={}){
  const slide=p.slides.add(); const position=frame(slideNo,shapeId);
  slide.charts.add('bar',{position,title,titleTextStyle:{typeface:'Nunito',fontSize:'10pt',fill:navy},categories,series,hasLegend:series.length>1,legend:{position:'bottom',textStyle:{typeface:'Nunito',fontSize:'8pt',fill:navy}},barOptions:{direction:options.direction??'column',grouping:'clustered',gapWidth:90},xAxis:{...axis},yAxis:{...axis,min:0,title:axisTitle(options.axisTitle??'MAE (MW)'),majorGridlines:{style:'solid',fill:'#EDF1F5',width:.5}},dataLabels:{showValue:true,position:'outEnd',numberFormatCode:options.format??'0.0',textStyle:{typeface:'Nunito',fontSize:'8pt',fill:navy}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0}});
  donorMap.push({donor:p.slides.items.length,slide:slideNo,shapeId});
}
bar(2,24,'Canadian graph benefit (MW)',['2024','2025'],[{name:'MAE reduction vs identity',values:[9.666389550152587,9.924198690468415],fill:teal}],{axisTitle:'MAE reduction (MW)'});
// Preserve the template's 3 x 3 serpentine process-diagram frame.
{
 const slide=p.slides.add(),f=frame(3,24),gap=8,w=(f.width-2*gap)/3,h=(f.height-2*gap)/3;
 const labels=['1. HFED + ECCC','2. 24-hour inputs','3. Dilated convolutions','5. Intertie GCN','4. Regional GRU','6. Daily residual head','7. Matched tests','8. Frozen 2026 check','9. Streamlit evidence'];
 // Reading order follows arrows across the first row, back along the second.
 const ordered=[labels[0],labels[1],labels[2],labels[5],labels[3],labels[4],labels[6],labels[7],labels[8]];
 for(let i=0;i<9;i++){
   const x=f.left+(i%3)*(w+gap),y=f.top+Math.floor(i/3)*(h+gap);
   const shape=slide.shapes.add({name:'Architecture '+i,geometry:'rect',position:{left:x,top:y,width:w,height:h},fill:'#EDF3F6',line:{style:'solid',fill:navy,width:.7}});
   shape.text=ordered[i]; shape.text.style={fontFamily:'Nunito',fontSize:'9pt',color:navy,alignment:'center',verticalAlignment:'middle'};
 }
 donorMap.push({donor:p.slides.items.length,slide:3,shapeId:24,allShapes:true});
}
bar(5,27,'Canada: same model, different graph',['2024','2025'],[
 {name:'Identity',values:[185.11148473866947,237.62072297961777],fill:gray},
 {name:'Intertie',values:[175.4450951885169,227.69652428914935],fill:teal}]);
bar(8,7,'Canada 2025: matched MAE',['Naive','XGBoost','LSTM','Base','Ours'],[{name:'MAE',values:[386.5454260721779,baseline('canada','test2025','xgboost'),baseline('canada','test2025','lstm'),metric('canada','test2025','arch_control'),metric('canada','test2025','dyn_gcn_intertie')],fill:teal}]);
{
 const slide=p.slides.add();const lines=['arch_control','dyn_gcn_intertie'].map((model,i)=>({name:i?'Our STGNN':'Matched base',values:Array.from({length:24},(_,hour)=>{const values=data.hourly.filter(r=>r.dataset==='canada'&&r.period==='test2025'&&r.model===model&&Number(r.hour)===hour).map(r=>Number(r.mae));return values.reduce((a,b)=>a+b,0)/values.length;}),line:{style:'solid',fill:i?teal:'#96A5B7',width:1.8}}));
 slide.charts.add('line',{position:frame(8,10),title:'Canada 2025: error by forecast hour',titleTextStyle:{typeface:'Nunito',fontSize:'10pt',fill:navy},categories:Array.from({length:24},(_,i)=>String(i)),series:lines,hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Nunito',fontSize:'8pt',fill:navy}},xAxis:{...axis,title:axisTitle('Local hour')},yAxis:{...axis,min:0,title:axisTitle('MAE (MW)'),majorGridlines:{style:'solid',fill:'#EDF1F5',width:.5}},chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0}});
 donorMap.push({donor:p.slides.items.length,slide:8,shapeId:10});
}
bar(9,30,'Canada Jan-Nov 2026: frozen model',['Daily naive','Our STGNN'],[{name:'MAE',values:[data.summary2026.naive_test2026full_mae,data.summary2026.winner_test2026full_mae_mean],fill:teal}]);
await (await PresentationFile.exportPptx(p)).save('reports/presentation_build/donor.pptx');
await fs.writeFile('reports/presentation_build/donor-map.json',JSON.stringify(donorMap,null,2));
console.log('Saved',donorMap.length,'native exhibits');
