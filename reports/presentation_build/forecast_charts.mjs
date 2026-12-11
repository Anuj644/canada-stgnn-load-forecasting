import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const modules='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const {Presentation,PresentationFile}=await import(pathToFileURL(path.join(modules,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const root='reports/presentation_build';
const evidence=JSON.parse(await fs.readFile(root+'/forecast_examples.json','utf8'));
const structure=JSON.parse(await fs.readFile(root+'/source_structure.json','utf8'));
const p=Presentation.create({slideSize:{width:1280,height:720}});
for(const [i,example] of evidence.examples.entries()){
 const g=structure[7].shapes.find(s=>s.id===String(i?10:7)).geometry;
 const position={left:Number(g[0].x)/9525,top:Number(g[0].y)/9525,width:Number(g[1].cx)/9525,height:Number(g[1].cy)/9525};
 const all=[...example.actual,...example.forecast],lo=Math.min(...all),hi=Math.max(...all),margin=(hi-lo)*.16;
 const axis={textStyle:{typeface:'Nunito',fontSize:'8.5pt',fill:'#1B2A49'},line:{style:'solid',fill:'#CBD5E1',width:.5}};
 const title=text=>({text,textStyle:{typeface:'Nunito',fontSize:'9pt',fill:'#1B2A49'}});
 const slide=p.slides.add();
 slide.charts.add('line',{
  position,title:`${example.state}, ${example.forecast_date}: forecast vs actual`,
  titleTextStyle:{typeface:'Nunito',fontSize:'10pt',fill:'#1B2A49'},
  categories:Array.from({length:24},(_,h)=>String(h)),
  series:[
   {name:'Actual demand',values:example.actual,line:{style:'solid',fill:'#1B2A49',width:2}},
   {name:'Forecast',values:example.forecast,line:{style:'dashed',fill:'#0D7F86',width:2}}
  ],
  hasLegend:true,legend:{position:'bottom',textStyle:{typeface:'Nunito',fontSize:'8.5pt',fill:'#1B2A49'}},
  xAxis:{...axis,title:title('Local hour')},
  yAxis:{...axis,title:title('Demand (MW)'),min:Math.max(0,Math.floor(lo-margin)),max:Math.ceil(hi+margin),majorGridlines:{style:'solid',fill:'#EDF1F5',width:.5}},
  chartFill:'#FFFFFF',plotAreaFill:'#FFFFFF',chartLine:{style:'solid',fill:'none',width:0},plotAreaLine:{style:'solid',fill:'none',width:0}
 });
}
await (await PresentationFile.exportPptx(p)).save(root+'/forecast-donor.pptx');
console.log('Created two editable forecast graphs from fresh model inference.');
