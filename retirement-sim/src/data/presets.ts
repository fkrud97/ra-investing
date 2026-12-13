import { z } from 'zod';
import { EtfSchema } from '../engine/schema';
import type { Etf } from '../engine';
import raw from './etfPresets.json';

export const ETF_PRESETS: Etf[] = z.array(EtfSchema).parse(raw);
