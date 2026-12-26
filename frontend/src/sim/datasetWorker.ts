import { analyzeDatasetQuality, type DatasetQualityReport } from './datasetQuality';
import type { DatasetFormat } from '../types';

export interface DatasetWorkerRequest {
  reqId: number;
  inputRevision: number;
  contentText: string;
  format: DatasetFormat;
  seqLenLimit: number;
}

export interface DatasetWorkerResponse {
  reqId: number;
  inputRevision: number;
  report?: DatasetQualityReport;
  error?: string;
}

const w = self as unknown as {
  onmessage: ((ev: MessageEvent<DatasetWorkerRequest>) => void) | null;
  postMessage: (msg: DatasetWorkerResponse) => void;
};

w.onmessage = (ev: MessageEvent<DatasetWorkerRequest>) => {
  const { reqId, inputRevision, contentText, format, seqLenLimit } = ev.data;
  try {
    w.postMessage({ reqId, inputRevision, report: analyzeDatasetQuality(contentText, format, seqLenLimit) });
  } catch (err) {
    w.postMessage({ reqId, inputRevision, error: err instanceof Error ? err.message : 'worker_error' });
  }
};
