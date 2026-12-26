import React from 'react';
import ReactDOM from 'react-dom/client';
import { App } from './App';
import { ErrorBoundary } from './components/ErrorBoundary';
import './index.css';

const PRELOAD_RELOAD_KEY = 'colab_vite_preload_reloaded';

if (typeof window !== 'undefined') {
  window.addEventListener('vite:preloadError', (event) => {
    try {
      const alreadyReloaded = sessionStorage.getItem(PRELOAD_RELOAD_KEY);
      if (!alreadyReloaded) {
        event.preventDefault();
        sessionStorage.setItem(PRELOAD_RELOAD_KEY, String(Date.now()));
        window.location.reload();
      }
    } catch {
      // ignore storage restriction
    }
  });
}

const rootEl = document.getElementById('root');
if (rootEl) {
  ReactDOM.createRoot(rootEl).render(
    <React.StrictMode>
      <ErrorBoundary scope="root">
        <App />
      </ErrorBoundary>
    </React.StrictMode>
  );
}
