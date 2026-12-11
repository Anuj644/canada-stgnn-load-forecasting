import fs from 'node:fs/promises';
import path from 'node:path';
import crypto from 'node:crypto';
import os from 'node:os';
import {pathToFileURL} from 'node:url';
const root=process.cwd();
const withPictures=process.argv.includes('--pictures');
const withForecast=process.argv.includes('--forecast');
const withDashboard=process.argv.includes('--dashboard');
const candidateName=withDashboard?'candidate-dashboard.pptx':withForecast?'candidate-forecast.pptx':withPictures?'candidate-pictures.pptx':'candidate.pptx';
const outputName=withDashboard?'STGNN_Presentation_Dashboard_Forecasts.pptx':withForecast?'STGNN_Presentation_Forecast_Results.pptx':withPictures?'STGNN_Presentation_With_Project_Pictures.pptx':'STGNN_Presentation_Research_Updated.pptx';
process.env.RUNTIME_NODE_MODULES='C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies/node/node_modules';
const skill='C:/Users/ragha/.codex/plugins/cache/openai-primary-runtime/presentations/26.1204.10027/skills/presentations';
const source='C:/Users/ragha/Downloads/STGNN_Presentation pre final.pptx';
const {finalizePresentation}=await import(pathToFileURL(path.join(skill,'container_tools/artifact_tool_utils.mjs')).href);
await fs.mkdir(path.join(root,'reports/presentation'),{recursive:true});
const staging=path.join(os.tmpdir(),'codex-stgnn-finalization');
await fs.mkdir(staging,{recursive:true});
await fs.mkdir(path.join(staging,'output'),{recursive:true});
await fs.mkdir(path.join(staging,'private'),{recursive:true});
const stagedCandidate=path.join(staging,'candidate-'+crypto.randomUUID()+'.pptx');
await fs.copyFile(path.join(root,'reports/presentation_build',candidateName),stagedCandidate);
const stagedFinal=path.join(staging,'output','validated-'+crypto.randomUUID()+'.pptx');
const result=await finalizePresentation({
 workspaceDir:staging,
 candidatePath:stagedCandidate,
 finalPath:stagedFinal,
 pythonExecutable:'C:/Program Files/WindowsApps/OpenAI.CodexPrimaryRuntime.v26-1204-27-0_26.1204.27.0_x64__3k8sg7r9htsxt/dependencies/python/python.exe',
 integrityValidatorPath:path.join(skill,'container_tools/inspect_presentation_package_integrity.py'),
 layoutValidatorPath:path.join(skill,'container_tools/inspect_presentation_layout_geometry.py'),
 sourcePresentationPath:source,sourceTemplatePath:source,
 requestedSlideCount:13,
 requiredNativeTableOwnerSlides:[7,10],requiredNativeChartOwnerSlides:(withPictures||withDashboard)?[2,5,9]:[2,5,8,9],
 layoutArgs:['--expected-slide-size-emu','12192000,6858000','--cover-role','preserve','--require-native-table-slide','7','--require-native-table-slide','10'],
 fontPolicy:{basis:'reference',families:['Nunito','Nunito ExtraBold','Fredoka SemiBold'],referencePath:source,referenceSha256:crypto.createHash('sha256').update(await fs.readFile(source)).digest('hex')},
 materializeLiteralChartWorkbooks:false,
 verifyArtifactToolImport:true,
 receiptPath:path.join(staging,'private','validation.json')
});
await fs.copyFile(stagedFinal,path.join(root,'reports/presentation',outputName));
await fs.copyFile(path.join(staging,'private','validation.json'),path.join(root,'reports/presentation_build',withDashboard?'validation-dashboard.json':withForecast?'validation-forecast.json':withPictures?'validation-pictures.json':'validation.json'));
console.log(JSON.stringify({outputName,sha256:result.finalSha256,bytes:result.byteCount},null,2));
