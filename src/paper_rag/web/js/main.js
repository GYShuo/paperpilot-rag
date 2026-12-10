import { initLibraryListeners, refreshImports, refreshModel, refreshPapers } from "./library.js";
import { initNotebookListeners } from "./notebook.js";
import { initQaListeners, loadReadingHistory } from "./qa.js";
import { get } from "./state.js";
import { initTopicsListeners } from "./topics.js";
import { initViewerListeners } from "./viewer.js";

export function initApp() {
  initViewerListeners();
  initLibraryListeners();
  initNotebookListeners();
  initTopicsListeners();
  initQaListeners();

  const art = get("art");
  if (art) {
    const hideArt = () => {
      (art.closest(".welcome-art-frame") || art).hidden = true;
    };
    art.addEventListener("error", hideArt);
    if (art.complete && !art.naturalWidth) hideArt();
  }

  void refreshModel();
  void refreshPapers();
  void refreshImports();
  void loadReadingHistory();
}

initApp();
