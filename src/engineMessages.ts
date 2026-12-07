export type BrowserEngine = 'choux' | 'lc0';

export type EngineRequest = {
  id: number;
  checkpoint: string;
  engine: BrowserEngine;
} & (
  | { type: 'load' }
  | { type: 'move'; moves: string[]; search?: 'tactical' | 'baseline' }
);

export type EngineResponse = { id: number } & (
  | { type: 'ready'; model: string }
  | { type: 'progress'; message: string }
  | { type: 'move'; move: string }
  | { type: 'error'; message: string }
);
