/**
 * Astrophysics constants and formatters synced with
 * data_artifacts/models_onnx/preprocess_config.json.
 */

export interface RestEmissionLine {
  readonly name: string;
  readonly restAngstrom: number;
}

export interface ShiftedEmissionLine extends RestEmissionLine {
  observedAngstrom: number;
  inWindow: boolean;
}

export interface StaggeredEmissionLine extends ShiftedEmissionLine {
  /** 0-based vertical stagger lane so nearby lines within 350 A never overlap. */
  lane: number;
}

export const SPECTRUM_WINDOW = {
  minA: 3800.0,
  maxA: 9200.0,
  numBins: 1024,
  previewBins: 64,
} as const;

export const REDSHIFT_GRID_META = {
  min: 0.0,
  max: 0.45,
  bins: 240,
  dz: 0.001875,
  bimodalMinSepZ: 0.03,
  bimodalMinRelHeight: 0.2,
} as const;

/** Exact 7 vacuum rest wavelengths from preprocess_config.json. */
export const REST_LINES_VAC_A: readonly RestEmissionLine[] = [
  { name: "[OII]", restAngstrom: 3728.48 },
  { name: "D4000", restAngstrom: 4000.0 },
  { name: "Hbeta", restAngstrom: 4862.68 },
  { name: "[OIII]", restAngstrom: 5008.24 },
  { name: "Halpha", restAngstrom: 6564.61 },
  { name: "[NII]", restAngstrom: 6585.27 },
  { name: "[SII]", restAngstrom: 6718.29 },
] as const;

export const REST_LINES_MAP: Record<string, number> = Object.fromEntries(
  REST_LINES_VAC_A.map((line) => [line.name, line.restAngstrom]),
);

/** Shift a rest-frame wavelength (Angstrom) to observed frame at redshift z. */
export function shiftWavelength(restAngstrom: number, z: number): number {
  return restAngstrom * (1 + z);
}

/** Return all 7 canonical vacuum lines shifted to observed wavelength at redshift z. */
export function getShiftedEmissionLines(
  z: number,
  windowMinA: number = SPECTRUM_WINDOW.minA,
  windowMaxA: number = SPECTRUM_WINDOW.maxA,
): ShiftedEmissionLine[] {
  const safeZ = Number.isFinite(z) ? z : 0;
  return REST_LINES_VAC_A.map((line) => {
    const observedAngstrom = shiftWavelength(line.restAngstrom, safeZ);
    return {
      ...line,
      observedAngstrom,
      inWindow: observedAngstrom >= windowMinA && observedAngstrom <= windowMaxA,
    };
  });
}

/**
 * Assign collision-free stagger lanes to shifted emission lines so labels closer
 * than minSeparationA (default 350 A) step vertically instead of overlapping.
 */
export function staggerEmissionLabels(
  lines: readonly ShiftedEmissionLine[],
  minSeparationA = 350,
  maxLanes = 4,
): StaggeredEmissionLine[] {
  const sorted = [...lines]
    .filter((line) => line.inWindow)
    .sort((a, b) => a.observedAngstrom - b.observedAngstrom);

  const laneLastX: number[] = [];
  return sorted.map((line) => {
    let chosenLane = -1;
    for (let i = 0; i < laneLastX.length; i++) {
      if (line.observedAngstrom - laneLastX[i] >= minSeparationA) {
        chosenLane = i;
        break;
      }
    }
    if (chosenLane === -1) {
      if (laneLastX.length < maxLanes) {
        chosenLane = laneLastX.length;
        laneLastX.push(line.observedAngstrom);
      } else {
        // Pick the lane whose previous label is farthest left.
        let bestIdx = 0;
        for (let i = 1; i < laneLastX.length; i++) {
          if (laneLastX[i] < laneLastX[bestIdx]) bestIdx = i;
        }
        chosenLane = bestIdx;
        laneLastX[bestIdx] = line.observedAngstrom;
      }
    } else {
      laneLastX[chosenLane] = line.observedAngstrom;
    }
    return { ...line, lane: chosenLane };
  });
}

export function fmtFixed(
  value: number | null | undefined,
  digits = 3,
  fallback = "n/a",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return value.toFixed(digits);
}

export function fmtPct(
  value: number | null | undefined,
  digits = 1,
  fromFraction = false,
  fallback = "n/a",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  const pct = fromFraction ? value * 100 : value;
  return `${pct.toFixed(digits)}%`;
}

export function fmtMs(
  value: number | null | undefined,
  digits = 1,
  fallback = "n/a",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  return `${value.toFixed(digits)} ms`;
}

export function fmtSigned(
  value: number | null | undefined,
  digits = 2,
  fallback = "n/a",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return fallback;
  }
  const rounded = value.toFixed(digits);
  if (value > 0 && Number(rounded) !== 0) {
    return `+${rounded}`;
  }
  return rounded;
}
