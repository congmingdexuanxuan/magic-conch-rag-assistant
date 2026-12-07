package com.spongebob.magic_conch_backend.mapper;

import com.baomidou.mybatisplus.extension.handlers.JacksonTypeHandler;
import com.fasterxml.jackson.core.JsonProcessingException;
import com.fasterxml.jackson.core.type.TypeReference;
import com.spongebob.magic_conch_backend.entity.ChatSource;
import java.util.List;

public class ChatSourcesTypeHandler extends JacksonTypeHandler {
    public ChatSourcesTypeHandler(Class<?> type) {
        super(type);
    }

    @Override
    protected List<ChatSource> parse(String json) {
        try {
            return getObjectMapper().readValue(json, new TypeReference<List<ChatSource>>() {});
        } catch (JsonProcessingException e) {
            throw new IllegalArgumentException("Invalid stored chat evidence", e);
        }
    }
}
