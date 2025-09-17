export interface PredictionInput {
    state_name: string;
    district_name: string;
    crop: string;
    area: number;
    production: number;
    year: number;
    zn?: number;
    fe?: number;
    cu?: number;
    mn?: number;
    b?: number;
    s?: number;
}

export interface PredictionOutput {
    predicted_yield: number;
    confidence_interval: [number, number];
}

export interface APIError {
    detail: string;
}