# GA-DCGCN-GRU: Amazon Reviews'23 All Beauty Rating Prediction

이 프로젝트는 Amazon Reviews'23 All Beauty 데이터를 대상으로 평점 예측(Rating Prediction)을 수행하는 연구 개발 프로젝트입니다.
주요 목표는 원 논문의 DCGCN-GRU baseline을 구현하고, 이후 Graph Attention과 Gated Adaptive Fusion을 결합한 GA-DCGCN-GRU 모델을 개발하는 것입니다.


<div align="center">
  <a href="https://github.io/dev-yeinchoi/GA-DCGCN-GRU/blob/main/26-1%20%E1%84%83%E1%85%A6%E1%84%8B%E1%85%B5%E1%84%90%E1%85%A5%E1%84%86%E1%85%A1%E1%84%8B%E1%85%B5%E1%84%82%E1%85%B5%E1%86%BC%E1%84%85%E1%85%A9%E1%86%AB.pdf" target="_blank">
    <img src="https://github.com/user-attachments/assets/6caf0dfa-3d01-49f3-bbb4-2b1ea8773a1b" width="800" alt="PDF 전체보기 클릭" style="border: 1px solid #eaecef;">
  </a>
  <p>이미지를 클릭하면 브라우저 뷰어에서 PDF 전체 내용을 스크롤하여 보실 수 있습니다.</p>
</div>



## 프로젝트 목적

- Amazon Reviews'23 All Beauty 데이터를 활용한 평점 예측 모델 개발
- 기존 DCGCN-GRU 기반 baseline 학습 및 정량 평가
- 이후 GAT 기반 그래프 학습 및 Gated Adaptive Fusion 개선 모델 구현 계획

## 데이터셋

- 데이터셋: Amazon Reviews'23
- 카테고리: All Beauty
- 주요 열: `user_id`, `parent_asin`, `rating`, `timestamp`
- 목표: 사용자-아이템 평점 예측

## 작업 내용

1. 데이터 준비 파이프라인 구현
2. baseline 모델 학습/평가 파이프라인 구축
3. 평가 지표: MSE, RMSE, MAE, Accuracy

## baseline 모델

- `GlobalMeanBaseline`: 훈련 평점의 전체 평균만 예측하는 단순 baseline
- `UserItemMeanBaseline`: 사용자 및 아이템 평균을 결합한 fallback baseline
- `MatrixFactorizationRegressor`: 사용자/아이템 임베딩 기반 MSE regression
- `DeepCrossingBaseline`: 사용자/아이템 임베딩 결합 후 Residual MLP로 평점 예측
