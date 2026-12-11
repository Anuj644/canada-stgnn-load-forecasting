import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
const root = 'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const {PresentationFile,FileBlob} = await import(pathToFileURL(path.join(root,'@oai/artifact-tool/dist/artifact_tool.mjs')).href);
const source=process.argv[2];
const output=process.argv[3];
await fs.mkdir(output,{recursive:true});
const presentation = await PresentationFile.importPptx(await FileBlob.load(source));
console.log('IMPORTED',presentation.slides.items.length);
const inspection=await presentation.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.name','elements.kind','elements.text','elements.position','elements.style']});
await fs.writeFile(path.join(output,'inspection.ndjson'),inspection.ndjson);
for (const [i,slide] of presentation.slides.items.entries()) {
  const png=await presentation.export({slide,format:'png',scale:1.25});
  await fs.writeFile(path.join(output,`slide-${i+1}.png`),new Uint8Array(await png.arrayBuffer()));
  console.log('RENDERED',i+1);
}
