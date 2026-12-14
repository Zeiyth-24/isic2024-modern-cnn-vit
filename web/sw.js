// Only cache the application's own public files. Never store patient inputs or reports.
const CACHE = "dermatriage-ui-20261215-v2";
const assets=["./","./index.html","./styles.css","./manifest.webmanifest","./icons/favicon.svg","./icons/icon-192.png","./icons/icon-512.png","./js/icons.js","./js/cropper.js","./js/inference.js","./js/report.js","./js/app.js","./models/model_meta.json","./models/isic2024_vision.onnx"].map(p=>new URL(p,self.registration.scope).href);
self.addEventListener("install", e=>e.waitUntil((async()=>{
  const cache=await caches.open(CACHE);
  await cache.addAll(assets.map(url=>new Request(url,{cache:"reload"})));await self.skipWaiting();
})()));
self.addEventListener("activate",e=>e.waitUntil((async()=>{
  for(const key of await caches.keys()){
    if(key==="isic2024-workbench-v1"||(key.startsWith("dermatriage-ui-")&&key!==CACHE))await caches.delete(key);
  }
  await self.clients.claim();
})()));
self.addEventListener("fetch",e=>{
  if(e.request.method!=="GET"||!assets.includes(e.request.url))return;
  e.respondWith((async()=>{const cache=await caches.open(CACHE);return (await cache.match(e.request))||fetch(e.request);})());
});
