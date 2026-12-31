(() => {
  "use strict";
  const $ = id => document.getElementById(id);
  const el = {
    dropzone:$("dropzone"), input:$("zipInput"), pick:$("pickButton"),
    start:$("startButton"), scan:$("scanButton"), cancel:$("cancelButton"), progress:$("progressPanel"),
    bar:$("progressBar"), stage:$("stageTitle"), status:$("statusText"), percent:$("percent"),
    error:$("errorBox"), errorTitle:$("errorTitle"), errorText:$("errorText"),
    result:$("resultPanel"), resultTitle:$("resultTitle"), meta:$("resultMeta"),
    download:$("download"), reportOverview:$("reportOverview"), reportText:$("reportText"),
    reportDetails:$("reportDetails"), reportDownload:$("reportDownload"),
    title:$("fileTitle"), hint:$("fileHint")
  };
  const supported = typeof Worker === "function" && typeof WebAssembly === "object" &&
    typeof File === "function" && typeof URL.createObjectURL === "function";
  const stages = {
    init:"Подготовка локального движка", extract:"Чтение ZIP-архива",
    scan:"Поиск автомобилей и комплектаций", convert:"Конвертация автомобиля",
    validate:"Проверка результата", done:"Обработка завершена"
  };
  let file = null, activeWorker = null, generation = 0, outputURL = null, reportURL = null;
  let currentRequest=null, compatibleRetry=null;
  const niceSize = bytes => {
    if (!Number.isFinite(bytes) || bytes < 0) return "размер неизвестен";
    if (bytes < 1024) return `${bytes} Б`;
    const mb = bytes / 1048576;
    if (mb < 1) return `${(bytes / 1024).toLocaleString("ru-RU",{maximumFractionDigits:1})} КБ`;
    if (mb < 1024) return `${mb.toLocaleString("ru-RU",{maximumFractionDigits:1})} МБ`;
    return `${(mb / 1024).toLocaleString("ru-RU",{maximumFractionDigits:2})} ГБ`;
  };
  function error(title, description) {
    $("errorReport").hidden=true;$("errorFailures").hidden=true;$("qualityRecovery").hidden=true;compatibleRetry=null;
    el.errorTitle.textContent = title;
    el.errorText.textContent = description;
    el.error.hidden = false;
  }
  function canStart(){return supported&&file&&(!catalog.length||(chosenVehicle&&(!chosenConfigs||(chosenConfigs.length>0&&chosenConfigs.length<=catalogLimit))));}
  function stopWorker() {
    generation++;
    if (activeWorker) { activeWorker.terminate(); activeWorker = null; }
    currentRequest=null;
    el.cancel.hidden = true;
    el.pick.disabled = !supported;
    catalogEls.panel.inert = false;
    $("audioOption").disabled = false;$("compatOption").disabled=false;$("strictOption").disabled=false;$("assetInputs").disabled=false;$("engineTarget").disabled=false;$("referenceMass").disabled=false;
    el.start.disabled = !canStart();if(el.scan)el.scan.disabled=!file||!supported;
  }
  function releaseOutput() {
    window.SSViewer.reset(false);
    if (outputURL) URL.revokeObjectURL(outputURL);
    if (reportURL) URL.revokeObjectURL(reportURL);
    outputURL = reportURL = null;
    el.download.removeAttribute("href");
    el.reportDownload.removeAttribute("href");
    $("errorReportDownload").removeAttribute("href");$("errorReport").hidden=true;
    el.result.hidden = true;$("exportNotice").hidden=true;$("exportFailures").hidden=true;$("errorFailures").hidden=true;$("qualityRecovery").hidden=true;compatibleRetry=null;
  }
  let selectRequest = 0;
  async function selectFile(next) {
    if (activeWorker || !supported || !(next instanceof File)) return;
    const token = ++selectRequest;
    window.SSViewer.reset(true);
    releaseOutput();
    resetCatalog();
    $("referenceMass").value=""; // A measured mass belongs only to its own vehicle.
    file = null;
    el.error.hidden = true;
    el.progress.hidden = true;
    el.start.disabled = true;if(el.scan)el.scan.disabled=true;
    el.dropzone.classList.remove("selected");
    el.title.textContent = "Архив автомобиля";
    el.hint.textContent = "Проверка файла…";
    try {
      if(next.size>1073741824)throw Error("Архив превышает лимит 1 ГБ. Раздели слишком большой мод на отдельные ZIP.");
      if (!/\.zip$/i.test(next.name)) throw Error("Выбери мод BeamNG.drive с расширением .zip.");
      const sig = new Uint8Array(await next.slice(0, 4).arrayBuffer());
      if (sig.length !== 4 || sig[0] !== 0x50 || sig[1] !== 0x4b ||
          !((sig[2]===3&&sig[3]===4)||(sig[2]===5&&sig[3]===6)||(sig[2]===7&&sig[3]===8))) {
        throw Error("Файл не похож на ZIP-архив. Выбери исходный архив мода.");
      }
      if (token !== selectRequest) return;
      file = next;
      el.title.textContent = file.name;
      el.hint.textContent = niceSize(file.size) + " · ZIP выбран";
      el.dropzone.classList.add("selected");
      el.pick.textContent = "Другой ZIP";
      el.start.disabled = false;if(el.scan)el.scan.disabled=false;
    } catch (e) {
      if (token !== selectRequest) return;
      el.hint.textContent = "Выбери файл или перетащи его сюда";
      el.pick.textContent = "Выбрать ZIP";
      error("Невозможно открыть файл", e.message || String(e));
    }
  }
  function progress(data) {
    el.progress.hidden = false;
    const raw = typeof data.stage === "string" ? data.stage : "";
    if(raw==="log"){if(data.message)el.status.textContent=String(data.message);return;}
    el.stage.textContent = stages[raw] || raw || stages.convert;
    const count = Number(data.pct);
    if (data.pct !== null && data.pct !== undefined && Number.isFinite(count)) {
      const shown = Math.max(0, Math.min(100,count));
      el.bar.value = shown;
      el.percent.textContent = `${Math.round(shown)}%`;
    } else {
      el.bar.removeAttribute("value");
      el.percent.textContent = "";
    }
    const message = data.message;
    el.status.textContent = typeof message === "string" && message ? message : "Идёт локальная обработка файла.";
  }
  const normArray = input => Array.isArray(input) ? input : [];

  let catalog = [], catalogLimit=128;
  let chosenVehicle = null, chosenConfigs = null;
  const catalogEls = {panel:$("catalogPanel"),vehicle:$("vehicleSelect"),message:$("catalogMessage"),
    fields:$("configFields"),counter:$("configCounter"),options:$("configOptions")};
  function resetCatalog(){
    catalog = [];catalogLimit=128;chosenVehicle=null;chosenConfigs=null;
    catalogEls.panel.hidden=true;catalogEls.fields.hidden=true;catalogEls.options.replaceChildren();
  }
  function entry(value){
    const object=value&&typeof value==="object"?value:{id:String(value),name:String(value)};
    const id=object.id ?? object.vehicle ?? object.prefix ?? object.key ?? object.path;
    if(id===null||id===undefined||String(id)==="")return null;
    return {id:String(id),name:String(object.name||object.title||object.family||id),
      configs:normArray(object.configs).map(c=>entry(c)).filter(Boolean)};
  }
  function updateConfigSelection(){
    const checks=Array.from(catalogEls.options.querySelectorAll('input[type="checkbox"]'));
    chosenConfigs=checks.filter(c=>c.checked).map(c=>c.value);
    const n=chosenConfigs.length;
    catalogEls.counter.textContent=`Выбрано ${n} из ${checks.length}. Максимум ${catalogLimit} на пакет.`;
    for(const c of checks)c.disabled=!c.checked&&n>=catalogLimit;
    el.start.disabled=!chosenVehicle||n===0||n>catalogLimit;
  }
  function chooseVehicle(){
    const v=catalog.find(c=>c.id===catalogEls.vehicle.value);
    chosenVehicle=v?.id??null;chosenConfigs=null;
    catalogEls.fields.hidden=true;catalogEls.options.replaceChildren();
    if(!v){el.start.disabled=true;return;}
    const n=v.configs.length;
    if(n>1){
      catalogEls.message.textContent=n>catalogLimit?`В модели ${n} комплектаций. Игра поддерживает не больше ${catalogLimit} в одном пакете; выбери нужные. Остальные не попадут в этот файл.`:`Найдено комплектаций: ${n}. Можно снять отметки, если нужен меньший файл (лимит 256 МиБ).`;
      catalogEls.fields.hidden=false;
      for(const config of v.configs){
        const row=document.createElement("label"),c=document.createElement("input"),name=document.createElement("span");
        c.type="checkbox";c.value=config.id;c.checked=n<=catalogLimit;c.addEventListener("change",updateConfigSelection);
        name.textContent=config.name;row.append(c,name);catalogEls.options.append(row);
      }
      updateConfigSelection();
    }else{
      catalogEls.message.textContent=n===0?"Выбрана эта модель. Все её найденные комплектации будут обработаны.":`Найдено комплектаций: ${n}. Все будут обработаны.`;
      el.start.disabled=false;
    }
  }
  function showCatalog(data){
    const vehicles=normArray(data.vehicles).map(v=>entry(v)).filter(Boolean);
    if(data.vehicle&&Array.isArray(data.configs)){
      const v=vehicles.find(c=>c.id===String(data.vehicle));
      if(v&&v.configs.length===0)v.configs=data.configs.map(c=>entry(c)).filter(Boolean);
    }
    if(!vehicles.length&&data.vehicle){
      const car=entry({id:data.vehicle,name:data.family||data.vehicle,configs:data.configs});
      if(car)vehicles.push(car);
    }
    if(!vehicles.length)throw Error(data.message||"Не удалось определить модели в архиве.");
    stopWorker();el.progress.hidden=true;catalog=vehicles;
    const limit=Number(data.limit);catalogLimit=Number.isInteger(limit)&&limit>0&&limit<=128?limit:128;
    $("firstConfigs").textContent=`Первые ${catalogLimit}`;
    catalogEls.vehicle.replaceChildren();
    const placeholder=document.createElement("option");placeholder.value="";placeholder.textContent="Выбери модель";catalogEls.vehicle.append(placeholder);
    for(const v of vehicles){const option=document.createElement("option");option.value=v.id;option.textContent=v.name;catalogEls.vehicle.append(option);}
    catalogEls.panel.hidden=false;
    catalogEls.message.textContent="В архиве несколько моделей. Выбери одну для пакета SSPF.";
    if(data.vehicle&&vehicles.some(v=>v.id===String(data.vehicle)))catalogEls.vehicle.value=String(data.vehicle);
    else if(vehicles.length===1)catalogEls.vehicle.value=vehicles[0].id;
    chooseVehicle();
    catalogEls.panel.scrollIntoView({block:"nearest",behavior:"instant"});
  }

  function friendlyReason(text) {
    const exact={
      "Unsupported vehicle dimensions for four-wheel car solver":"Габариты пока не поддерживаются четырёхколёсной физикой игры",
      "No supported differences from ":"Нет поддерживаемых отличий от ",
      "No surface geometry":"Нет геометрии кузова"
    };
    if(exact[text])return exact[text];
    if(String(text).startsWith('Unsupported vehicle dimensions'))return 'Габариты вне возможностей текущей четырёхколёсной физики: '+String(text).split(':').slice(1).join(':');
    if(String(text).includes('independent wheel hubs'))return 'У машины больше четырёх независимых хабов; её нельзя честно перенести как 4-колёсную.';
    if(String(text).includes('normal-aware LOD exceeds mobile caps'))return 'Даже после безопасной оптимизации модель превышает лимит геометрии: '+String(text).split(':').slice(1).join(':');
    if(String(text).includes('Family size cap'))return 'Семейство превысило 256 МиБ; выбери меньше комплектаций.';
    const duplicate=String(text).match(/^No supported differences from (.+?) beyond display name\/audio; not exporting a renamed copy$/);
    if(duplicate)return "Нет поддерживаемых отличий от "+duplicate[1]+". Копия не создана.";
    return String(text??"");
  }
  function asText(value) {
    if (typeof value === "string" || typeof value === "number") return String(value);
    if (value && typeof value === "object") {
      const name = value.name || value.id || value.file || value.path || value.config || "";
      const issue = friendlyReason(value.error || value.message || value.reason || value.warning || "");
      return name && issue ? name + ": " + issue : (name || issue || JSON.stringify(value));
    }
    return String(value ?? "");
  }
  function showRejected(id,bad) {
    const details=$(id), list=details.querySelector("ul");list.replaceChildren();
    details.hidden=bad.length===0;details.open=true;
    details.querySelector("summary").textContent=`Не вошли в пакет: ${bad.length}`;
    const statuses={quality:"не хватает исходных данных",capacity:"лимит пакета",unsupported:"не поддерживается"};
    for(const v of bad){
      const li=document.createElement("li"), name=document.createElement("b"), reason=document.createElement("span");
      name.textContent=v?.name||v?.id||"Комплектация";
      reason.textContent=(statuses[v?.status]?statuses[v.status]+": ":"")+friendlyReason(v?.error||v?.reason||v?.message||asText(v));
      li.append(name,reason);list.append(li);
    }
  }
  function reportList(heading, values, warning = false) {
    if (!values.length) return;
    const h = document.createElement("h3");
    h.textContent = heading;
    if (warning) h.className = "warn";
    const ul = document.createElement("ul");
    for (const value of values) {
      const li = document.createElement("li"); li.textContent = asText(value); ul.append(li);
    }
    if(values.length>6){
      const details=document.createElement("details"),summary=document.createElement("summary");
      summary.textContent=heading+" ("+values.length+")";if(warning)summary.className="warn";
      details.append(summary,ul);el.reportOverview.append(details);
    }else el.reportOverview.append(h,ul);
  }
  function showReport(input) {
    const report = input && typeof input === "object" ? input : {message: String(input ?? "Отчёт не предоставлен")};
    const good = normArray(report.supported);
    const bad = normArray(report.failed).concat(normArray(report.unsupported),normArray(report.skipped));
    const warnings = normArray(report.warnings).concat(normArray(report.unsupportedFiles),normArray(report.unsupported_files),normArray(report.skippedFiles),normArray(report.skipped_files));
    const counters = document.createElement("div"); counters.className = "count";
    if (good.length || Array.isArray(report.supported)) {
      const n = document.createElement("span"); n.textContent = `Перенесено: ${good.length}`; counters.append(n);
    }
    if (bad.length) {
      const n = document.createElement("span");n.textContent = `Пропущено: ${bad.length}`;n.className = "warn";counters.append(n);
    }
    const requested=Array.isArray(report.requested)?report.requested.length:good.length+bad.length;
    const available=Number(report.available);
    if(Number.isFinite(available)&&available>requested){
      const n=document.createElement("span");n.textContent=`Выбрано: ${requested} из ${available}`;n.className="neutral";counters.append(n);
    }
    el.reportOverview.replaceChildren(counters);
    reportList("Перенесённые комплектации",good.map(v => {
      if (!v || typeof v !== "object") return v;
      const meta = [v.quality==="source-checked"?"исходные данные проверены":"приближённо ("+normArray(v.quality_issues).length+" ограничений)"];
      if(Array.isArray(v.lamps?.triangles)){const [fl,fr,rl,rr]=v.lamps.triangles;meta.push('Фары '+(+!!fl + +!!fr)+'/2 · стопы '+(+!!rl + +!!rr)+'/2');}
      if(v.lamps?.version===2)meta.push(`оптика UV (${v.lamps.source_uv_vertices} вершин)`);
      else if(v.lamps?.version===1)meta.push("оптика v1");else meta.push("нет подтверждённой оптики");
      if(v.lamps?.omitted_glowmap_domains?.length)meta.push("UV: пропущено "+v.lamps.omitted_glowmap_domains.length);
      meta.push(v.source_audio?"родной звук":"без родного звука");
      if(v.mass_calibration)meta.push(`калибровка массы ${v.mass_calibration.delta_kg>=0?"+":""}${Math.round(v.mass_calibration.delta_kg)} кг`);
      if (Number.isFinite(v.mass_kg)) meta.push(`${Math.round(v.mass_kg)} кг`);
      if (Number.isFinite(v.triangles)) meta.push(`${Math.round(v.triangles).toLocaleString("ru-RU")} треуг.`);
      if (Number.isFinite(v.source_nodes)&&Number.isFinite(v.nodes)) meta.push(`узлы ${v.source_nodes} → ${v.nodes}`);
      if (Number.isFinite(v.source_beams)&&Number.isFinite(v.beams)) meta.push(`балки ${v.source_beams} → ${v.beams}`);
      if (Number.isFinite(v.wheels)) meta.push(`${v.wheels} колёс`);
      return (v.name || v.id || "Комплектация") + (meta.length ? " · " + meta.join(" · ") : "");
    }));
    reportList("Чем перенос отличается от оригинала",[...new Set(good.flatMap(v=>normArray(v.target_adaptations)))],true);
    showRejected("exportFailures",bad);
    reportList("Что пришлось заменить",good.flatMap(v=>normArray(v.quality_issues).map(q=>(v.name||v.id)+": "+q.message+(q.detail?" · "+q.detail:""))),true);
    const collisionRows=good.filter(v=>v.self_collision).map(v=>{
    const c=v.self_collision; const name=v.name||v.id;
    if(!c.enabled) return name+": физическая поверхность не подтверждена ("+(c.reason||"нет данных")+")";
    const approximate=normArray(c.visual_fallback_owners).length,missing=normArray(c.missing_verified_roles);
    return name+": "+c.exterior_nodes+" внешних узлов, "+c.triangles+" треугольников опоры, добавлено диагоналей: "+normArray(c.added_braces).length+
      (approximate?"; восстановлено по 3D-модели деталей: "+approximate:"")+(missing.length?"; непроверенные зоны: "+missing.join(", "):"");
  });
  if(collisionRows.length) reportList("Контакты капота, дверей и багажника",collisionRows,true);
  const variantWarnings = good.flatMap(v => normArray(v?.warnings).map(w => `${v.name || v.id || "Комплектация"}: ${asText(w)}`));
    reportList("Ограничения и предупреждения",[...warnings,...variantWarnings],true);
    if (report.partial && !bad.length) reportList("Неполный перенос",["Смотри полный отчёт: некоторые функции исходного мода не были перенесены."],true);
    const json = JSON.stringify(report,null,2);
    el.reportText.textContent = json;
    el.reportDetails.classList.remove("empty");
    reportURL = URL.createObjectURL(new Blob([json], {type:"application/json;charset=utf-8"}));
    el.reportDownload.href = reportURL;
    el.reportDownload.download = "conversion-report.json";
    const partial = report.partial || bad.length > 0 || good.some(v=>v.quality!=="source-checked");
    const badge = el.result.querySelector(".tag");
    badge.className = "tag" + (partial ? " warning" : " success");
    badge.textContent = partial ? "С ОГРАНИЧЕНИЯМИ" : "ИСТОЧНИКИ ПРОВЕРЕНЫ";
    const approximate=good.filter(v=>v.quality!=="source-checked").length;
    const notice=$("exportNotice");notice.hidden=!partial;
    if(partial){
      notice.textContent=`В пакет вошли ${good.length} из ${requested} выбранных комплектаций.`+
        (approximate?` Приближённых: ${approximate}. Это не точные копии BeamNG.`:" Все включённые прошли проверку исходных данных.")+
        (bad.length?` Не вошли: ${bad.length}; смотри причины ниже.`:"")+
        " Нажимая «Скачать», ты выбираешь именно этот результат с указанными ограничениями.";
      const extension=/\.sspk$/i.test(el.download.download)?"SSPK":"SSPF";
      el.download.firstChild.nodeValue=`Скачать ${good.length} из ${requested} · ${extension} `;
    }
  }
  function finish(data) {
    if (!(data.blob instanceof Blob) || !data.blob.size) throw Error("Конвертер не вернул готовый файл.");
    const fallback = file.name.replace(/\.zip$/i,"")+".sspf";
    const raw = typeof data.filename === "string" ? data.filename.split(/[\\/]/).pop() : fallback;
    let filename = raw.replace(/[<>:"|?*\x00-\x1f]/g,"_").trim() || fallback;
    if (!/\.ssp[fk]$/i.test(filename)) filename += ".sspf";
    outputURL = URL.createObjectURL(data.blob);
    el.download.href = outputURL;
    el.download.download = filename;
    const extension = /\.sspk$/i.test(filename) ? "SSPK" : "SSPF";
    el.download.firstChild.nodeValue = `Скачать ${extension} `;
    el.resultTitle.textContent = filename;
    el.meta.textContent = niceSize(data.blob.size) + " · " + (extension==="SSPF"?"Семейство автомобилей":"Одна комплектация");
    el.result.querySelector(".small").textContent = "В игре открой гараж → импорт и выбери полученный пакет ."+extension.toLowerCase()+".";
    const req=currentRequest;
    showReport(data.report);
    window.SSViewer.attach(data,req,()=>start("convert"));
    stopWorker();
    progress({stage:"done",message:"Готовый пакет собран непосредственно на этом устройстве.",pct:100});
    el.result.hidden = false;
    el.result.scrollIntoView({block:"start",behavior:"instant"});
  }
  function showQualityRecovery(report,request) {
    if(!request||request.file!==file||request.options.quality_policy!=="strict")return;
    const failed=normArray(report.failed), recoverable=failed.filter(v=>v.status==="quality");
    const good=normArray(report.supported);
    if(!recoverable.length&&!good.length)return;
    compatibleRetry=request;
    $("compatRecoveryText").hidden=!recoverable.length;$("retryCompatible").hidden=!recoverable.length;
    $("exactRecoveryText").hidden=!good.length;$("retryExact").hidden=!good.length;
    $("retryExact").textContent=`Собрать строго прошедшие ${good.length} из ${normArray(report.requested).length}`;
    const container=$("qualityEvidence");container.replaceChildren();
    for(const variant of recoverable){
      const details=document.createElement("details"),label=document.createElement("summary");
      label.textContent=(variant.name||variant.id)+": что отсутствует";details.append(label);
      const list=document.createElement("ul"),evidence=variant.source_evidence||{};
      for(const [title,entries] of [["Детали JBeam",evidence.missing_selected_parts],["Меши",evidence.missing_flex_meshes],["Текстуры",evidence.missing_textures],["UV",evidence.missing_uv]]){
        const arr=normArray(entries);if(!arr.length)continue;
        const li=document.createElement("li");li.textContent=title+" ("+arr.length+"): "+arr.join(", ");list.append(li);
      }
      for(const q of normArray(variant.quality_issues)){
        const li=document.createElement("li");li.textContent=q.message+(q.detail?": "+q.detail:"");list.append(li);
      }
      details.append(list);container.append(details);
    }
    $("qualityRecovery").hidden=false;
    el.error.scrollIntoView({block:"start",behavior:"instant"});
  }
  function abortWithError(message, report) {
    const request=currentRequest;currentRequest=null;
    stopWorker();
    el.progress.hidden = true;
    error("Не удалось завершить конвертацию", message);
    if(report&&typeof report==="object"){
      const failures=normArray(report.failed);
      if(failures.length){el.errorText.textContent=message+` Прошли: ${normArray(report.supported).length} из ${normArray(report.requested).length}; отклонено: ${failures.length}.`;showRejected("errorFailures",failures);}
      const hints=[...new Set(normArray(report.failed).flatMap(v=>normArray(v.source_evidence?.local_archive_hints).filter(x=>x.local_archive_hint).map(x=>x.required_folder+" (например, "+x.local_archive_hint+")")))];
      if(hints.length)el.errorText.textContent+=" Нужны исходные ресурсы по путям: "+hints.slice(0,5).join(", ")+".";
      const raw=JSON.stringify(report,null,2);$("errorReportText").textContent=raw;
      if(reportURL)URL.revokeObjectURL(reportURL);
      reportURL=URL.createObjectURL(new Blob([raw],{type:"application/json;charset=utf-8"}));
      $("errorReportDownload").href=reportURL;$("errorReport").hidden=false;
      showQualityRecovery(report,request);
    }
  }
  function start(mode="convert",retry=null,retryPolicy="compatibility") {
    if ((retry?(!file||retry.file!==file||!supported):(mode==="scan"?(!file||!supported):!canStart())) || activeWorker) return;
    const id = ++generation;
    releaseOutput();
    el.error.hidden = true;
    el.start.disabled = true; if(el.scan)el.scan.disabled=true; el.pick.disabled = true; el.cancel.hidden = false;
    catalogEls.panel.inert = true;$("audioOption").disabled=true;$("compatOption").disabled=true;$("strictOption").disabled=true;$("assetInputs").disabled=true;$("engineTarget").disabled=true;$("referenceMass").disabled=true;
    progress({stage:"init",message:"Запускаем обработчик в фоне. Первый запуск может занять время."});
    el.progress.scrollIntoView({block:"nearest",behavior:"instant"});
    try {
      const worker = new Worker("./worker.js?v=6.1.0");
      activeWorker = worker;
      worker.onerror = event => {
        if (id !== generation) return;
        event.preventDefault();
        abortWithError(event.message || "Не удалось запустить локальный движок. Проверь доступность файлов конвертера.");
      };
      worker.onmessageerror = () => {
        if (id === generation) abortWithError("Не удалось прочитать ответ движка.");
      };
      worker.onmessage = event => {
        if (id !== generation) return;
        const data = event.data || {};
        try {
          if (data.type === "progress") progress(data);
          else if (data.type === "catalog") showCatalog(data);
          else if (data.type === "success") finish(data);
          else if (data.type === "error") abortWithError(String(data.message || data.error || "Движок не смог обработать этот архив."),data.report);
        } catch (e) {
          releaseOutput();
          abortWithError(e.message || String(e));
        }
      };
      const options={quality_policy:$('compatOption').checked?'compatibility':'strict',include_audio:$("audioOption").checked,engine_target:$("engineTarget").value};
      const ref=$("referenceMass");if(!retry&&mode==="convert"&&ref.value.trim()!==""){const m=Number(ref.value);if(!Number.isFinite(m)||m<520||m>8500)throw Error("Контрольная масса должна быть от 520 до 8500 кг.");options.reference_mass_kg=m;}
      Object.assign(options,window.SSViewer.options());
      if(chosenVehicle)options.vehicle=chosenVehicle;
      if(chosenConfigs)options.configs=chosenConfigs.slice();
      let request;
      if(retry){
        const retryOptions={...retry.options,quality_policy:retryPolicy};
        if(retryPolicy==="strict")retryOptions.allow_partial_exact=true;else delete retryOptions.allow_partial_exact;
        request={type:"convert",file:retry.file,options:retryOptions,dependencies:retry.dependencies.slice()};
      }else request={type:mode,file,options,dependencies:mode==="convert"?Array.from($("assetInputs").files||[]):[]};
      currentRequest=request;
      worker.postMessage(request);
    } catch (e) {
      abortWithError(e.message || String(e));
    }
  }
  function cancel() {
    if (!activeWorker) return;
    stopWorker();
    releaseOutput();
    el.progress.hidden = true;
    error("Конвертация отменена", "Файл не отправлялся в интернет. Можно повторить запуск или выбрать другой архив.");
  }
  el.pick.addEventListener("click", () => { if (!activeWorker) el.input.click(); });
  el.input.addEventListener("change", () => {
    const next = el.input.files?.[0];
    el.input.value = "";
    if (next) selectFile(next);
  });
  function clearCompatibilityRetry(){compatibleRetry=null;$("qualityRecovery").hidden=true;}
  function updateQualityPolicy(){
    const compatible=$("compatOption").checked;
    $("qualityPolicyWarning").textContent=compatible?
      "Важно: совместимый режим допускает приближённые массу, физику, материалы и другие отсутствующие исходные данные. Неподдерживаемые машины и комплектации не попадут в пакет; все причины будут указаны. Это не перенос 1:1.":
      "Строгая проверка отклонит комплектации с неподтверждёнными исходными данными. Если прошла только часть, сможешь отдельно собрать прошедшие без приближённых. Даже проверенные модели адаптированы к физике SteelSpring, не 1:1.";
    el.start.firstChild.nodeValue=compatible?"Конвертировать (совместимый) ":"Конвертировать (строгий) ";
  }
  $("compatOption").addEventListener("change",updateQualityPolicy);
  $("strictOption").addEventListener("change",updateQualityPolicy);
  updateQualityPolicy();
  for(const field of [$("audioOption"),$("compatOption"),$("strictOption"),$("assetInputs"),$("engineTarget"),$("referenceMass"),catalogEls.panel]){
    field.addEventListener("change",clearCompatibilityRetry);
  }
  catalogEls.vehicle.addEventListener("change",chooseVehicle);
  $("firstConfigs").addEventListener("click",()=>{
    if(activeWorker)return;
    clearCompatibilityRetry();
    Array.from(catalogEls.options.querySelectorAll('input[type="checkbox"]')).forEach((input,i)=>input.checked=i<catalogLimit);
    updateConfigSelection();
  });
  $("clearConfigs").addEventListener("click",()=>{
    if(activeWorker)return;
    clearCompatibilityRetry();
    catalogEls.options.querySelectorAll('input[type="checkbox"]').forEach(input=>input.checked=false);
    updateConfigSelection();
  });
  $("retryCompatible").addEventListener("click",()=>{
    const request=compatibleRetry;if(!request||request.file!==file||activeWorker)return;
    $("compatOption").checked=true;updateQualityPolicy();start("convert",request);
  });
  $("retryExact").addEventListener("click",()=>{
    const request=compatibleRetry;if(!request||request.file!==file||activeWorker)return;
    $("strictOption").checked=true;updateQualityPolicy();start("convert",request,"strict");
  });
  el.start.addEventListener("click", ()=>start("convert"));
  if(el.scan)el.scan.addEventListener("click",()=>start("scan"));
  el.cancel.addEventListener("click", cancel);
  const hasFiles = e => Array.from(e.dataTransfer?.types || []).includes("Files");
  ["dragenter","dragover"].forEach(event => el.dropzone.addEventListener(event,e=>{
    if (!hasFiles(e)) return; e.preventDefault(); if (!activeWorker) {el.dropzone.classList.add("dragging"); e.dataTransfer.dropEffect="copy";}
  }));
  el.dropzone.addEventListener("dragleave",e=>{if (!el.dropzone.contains(e.relatedTarget)) el.dropzone.classList.remove("dragging");});
  el.dropzone.addEventListener("drop",e=>{
    e.preventDefault(); e.stopPropagation(); el.dropzone.classList.remove("dragging");
    if (activeWorker) return;
    const files=e.dataTransfer?.files;
    if (files?.length===1) selectFile(files[0]);
    else if(files?.length>1) error("Нужен один архив","Выбери один ZIP с автомобилем за раз.");
  });
  // Prevent a ZIP accidentally dropped elsewhere from replacing this page.
  window.addEventListener("dragover", e=>{if(hasFiles(e)) e.preventDefault();});
  window.addEventListener("drop", e=>{if(hasFiles(e)) e.preventDefault();});
  window.addEventListener("pagehide",e=>{if(!e.persisted){stopWorker();releaseOutput();}});
  window.SSViewer.init();
  if (!supported) {
    el.pick.disabled = true;
    error("Этот браузер не поддерживает локальный движок","Открой страницу в актуальном Chrome, Edge, Firefox или Safari с поддержкой WebAssembly и Web Worker.");
  }
})();