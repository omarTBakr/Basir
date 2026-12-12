# Basir's Postgres: the same postgres:17.10-alpine as before, plus the pgvector extension
# (keyframe embeddings for Phase 1). It stays on Alpine on purpose: the existing data volume's
# databases use the en_US.utf8 collation of musl libc, and moving them to a Debian (glibc) image
# such as pgvector/pgvector would re-order text and leave MLflow's and Airflow's indexes corrupt.
FROM postgres:17.10-alpine

ARG PGVECTOR_VERSION=v0.8.7
ARG PGVECTOR_COMMIT=f37c13f68b57d2c3472b2214fbcff699d6d34876

RUN apk add --no-cache --virtual .build git build-base clang21 llvm21 \
 && git clone --branch "${PGVECTOR_VERSION}" --depth 1 https://github.com/pgvector/pgvector.git /tmp/pgvector \
 && test "$(git -C /tmp/pgvector rev-parse HEAD)" = "${PGVECTOR_COMMIT}" \
 && make -C /tmp/pgvector OPTFLAGS="" \
 && make -C /tmp/pgvector install \
 && rm -rf /tmp/pgvector \
 && apk del .build
