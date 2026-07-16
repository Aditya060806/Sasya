/* Sasya frontend config.
   Same-origin by default (the FastAPI backend serves this UI at /ui).

   When you host this static frontend separately from the backend (e.g. on Vercel),
   set SASYA_API_BASE to your deployed backend URL, for example:
       window.SASYA_API_BASE = "https://aditya060806-sasya.hf.space";
   Leave it empty ("") for same-origin. No trailing slash needed. */
window.SASYA_API_BASE = "";
