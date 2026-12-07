package com.spongebob.magic_conch_backend.entity;

import com.fasterxml.jackson.annotation.JsonInclude;

@JsonInclude(JsonInclude.Include.NON_NULL)
public record ChatSource(String id, String standardCode, String clause, String pdfPage,
                         String excerpt, String assetRef) {}
